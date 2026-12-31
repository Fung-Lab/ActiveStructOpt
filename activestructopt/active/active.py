from activestructopt.common.registry import registry, setup_imports
from activestructopt.simulation.base import ASOSimulationException
from activestructopt.model.calibration import (CalibratedEnsemble,
  fresh_samples, predict_suggestions)
from pymatgen.core.structure import Structure
from collections import OrderedDict
from traceback import format_exc
import numpy as np
import subprocess
import torch
import json
import time
import os
import gc
import copy

def load_structures(file):
  """The suggested structures saved by ActiveLearning.opt_step, a list for
  each objective. Files written before multiple objectives have the list of
  one, and those before multiple suggestions a single 'structure'."""
  with open(file, 'rb') as f:
    data = json.load(f)
  if 'structures' in data:
    structures = data['structures']
    if len(structures) > 0 and isinstance(structures[0], dict):
      structures = [structures]
    return [[Structure.from_dict(s) for s in l] for l in structures]
  return [[Structure.from_dict(data['structure'])]]

def load_predictions(file):
  """The predictions for the suggested structures saved by
  ActiveLearning.opt_step, a list for each objective (None in files written
  before they were saved)."""
  with open(file, 'rb') as f:
    predictions = json.load(f).get('predictions')
  if predictions and isinstance(predictions[0], dict):
    return [predictions] # written before multiple objectives
  return predictions

def load_optimizer_logs(file):
  """The optimizer's logs saved by ActiveLearning.opt_step, one for each
  objective (None if it did not log)."""
  with open(file, 'rb') as f:
    data = json.load(f)
  if 'optimizer_log' in data: # written before multiple objectives
    return [data['optimizer_log']]
  return data.get('optimizer_logs')

def code_version():
  """The git commit of this package, and whether tracked files were changed
  since, as a dict (None if not known, e.g. without git)."""
  git = ['git', '--no-optional-locks', '-C', os.path.dirname(
    os.path.abspath(__file__))]
  try:
    commit, changes = [subprocess.run(git + args, capture_output = True,
      text = True, timeout = 30, check = True).stdout.strip() for args in (
      ['rev-parse', 'HEAD'], ['status', '--porcelain',
      '--untracked-files=no'])]
  except (OSError, subprocess.SubprocessError):
    return None
  return {'commit': commit, 'modified': changes != ''}

class ActiveLearning():
  def __init__(self, simfuncs, targets, initial_structure, index = -1, 
    config = None, target_structure = None, progress_file = None, 
    model_params_file = None, verbosity = 2, save_structures = True,
    save_progress_dir = None, save_initialization = False,
    override_config = False, sbatch = False):
    """sbatch: whether optimize will be run with an sbatch_template, so
    opt_step runs in the GPU job, and this process only submits the jobs and
    runs the simulations. The models, optimizer constraints and energy model
    are then only used in the GPU job, so they are not built here, and nor
    are the sampler and its constraints when resuming from a progress_file
    (on a fresh start they are needed to sample the initial dataset)."""

    setup_imports()

    self.sbatch = sbatch
    self.simfuncs = simfuncs
    self.index = index
    self.verbosity = verbosity

    self.last_prog_file = progress_file
    self.model_params = [None for _ in range(len(simfuncs))]
    self.model_errs = [[] for _ in range(len(simfuncs))]
    self.model_metrics = [[] for _ in range(len(simfuncs))]
    self.opt_obj_values = []
    self.new_structure_predictions = []
    # The predictions for the structures returned by the last opt_step
    self.suggestion_predictions = None
    # The logs of the last opt_step's optimizer, one for each objective, if it
    # made them (e.g. USPEX with save_log), and those of all the steps, saved
    # in the progress file
    self.step_optimizer_logs = None
    self.optimizer_logs = []
    self.target_structure = target_structure
    self.save_structures = save_structures
    if not (target_structure is None):
      self.target_predictions = []

    if progress_file is not None:
      if progress_file.split(".")[-1] == 'json':
        with open(progress_file, 'rb') as f:
          progress_dict = json.load(f)
          self.configs = progress_dict['configs'] if not override_config else [
            simfunc.setup_config(config) for simfunc in simfuncs]
          self.check_objectives()
          self.optimizer_logs = progress_dict.get('optimizer_logs', [])

          # The resumed dataset does not sample, and in sbatch mode the
          # optimizer (the other user of the sampler) runs in the GPU job
          self.sampler_constraints = []
          self.sampler = None
          if not sbatch:
            for constraint_config in self.configs[0]['aso_params']['sampler_constraints']:
              constraint_cls = registry.get_constraint_class(constraint_config['name'])
              self.sampler_constraints.append(constraint_cls(**(constraint_config['args'])))
            sampler_cls = registry.get_sampler_class(
              self.configs[0]['aso_params']['sampler']['name'])
            self.sampler = sampler_cls(initial_structure, self.sampler_constraints,
              **(self.configs[0]['aso_params']['sampler']['args']))
          dataset_cls = registry.get_dataset_class(
            self.configs[0]['aso_params']['dataset']['name'])
          self.dataset = dataset_cls(simfuncs, self.sampler, initial_structure, 
            targets, self.configs[0]['dataset'], 
            progress_dict = progress_dict['dataset'], **(
            self.configs[0]['aso_params']['dataset']['args']))
          if model_params_file is not None:
            with open(progress_file, 'rb') as f2:
              model_params_dict = json.load(f2)
              self.model_params = []
              for i in range(len(model_params_dict['model_params'])):
                kparams = OrderedDict()
                for key, value in model_params_dict['model_params'][i].items():
                  kparams[key] = torch.tensor(value)
                self.model_params.append(kparams)
          else:
            self.model_params = []
            for i in range(len(progress_dict['model_params'])):
              kparams = OrderedDict()
              for key, value in progress_dict['model_params'][i].items():
                kparams[key] = torch.tensor(value)
              self.model_params.append(kparams)
      else:
        raise Exception("Progress file should be .pkl or .json") 

    else:
      self.iteration = 0
      self.configs = [simfunc.setup_config(copy.deepcopy(config)
        ) for simfunc in simfuncs]
      self.check_objectives()

      self.sampler_constraints = []
      for constraint_config in self.configs[0]['aso_params']['sampler_constraints']:
        constraint_cls = registry.get_constraint_class(constraint_config['name'])
        self.sampler_constraints.append(constraint_cls(**(constraint_config['args'])))

      sampler_cls = registry.get_sampler_class(
        self.configs[0]['aso_params']['sampler']['name'])
      self.sampler = sampler_cls(initial_structure, self.sampler_constraints,
        **(self.configs[0]['aso_params']['sampler']['args']))
      dataset_cls = registry.get_dataset_class(
        self.configs[0]['aso_params']['dataset']['name'])
      self.dataset = dataset_cls(simfuncs, self.sampler, initial_structure, 
        targets, self.configs[0]['dataset'], **(
        self.configs[0]['aso_params']['dataset']['args']))

    # Only used by opt_step, which runs in the GPU job in sbatch mode
    self.models = None
    self.opt_constraints = []
    # Optional energy model, added to the optimizer objective scaled by the
    # optimizer's energy_scale
    self.energy_model = None
    if not sbatch:
      model_cls = registry.get_model_class(
        self.configs[0]['aso_params']['model']['name'])

      self.models = [model_cls(self.configs[i], self.simfuncs[i],
            **(self.configs[i]['aso_params']['model']['args'])
            ) if self.configs[i]['aso_params']['model']['name'
            ] == "GroundTruth" else model_cls(self.configs[i],
            **(self.configs[i]['aso_params']['model']['args'])) for i in range(
              len(self.simfuncs))]

      for constraint_config in self.configs[0]['aso_params']['opt_constraints']:
        constraint_cls = registry.get_constraint_class(constraint_config['name'])
        self.opt_constraints.append(constraint_cls(**(constraint_config['args'])))

      energy_config = self.configs[0]['aso_params'].get('energy')
      if energy_config is not None:
        energy_cls = registry.get_energy_class(energy_config['name'])
        self.energy_model = energy_cls(**(energy_config.get('args', {})))

    self.traceback = None
    self.error = None
    self.model_params_file = 'None'

    if save_progress_dir is not None and save_initialization:
      if self.verbosity == 0 or self.verbosity == 0.5:
        self.save(os.path.join(save_progress_dir, str(self.index) + "_0.json"))
        self.last_prog_file = os.path.join(save_progress_dir, 
          str(self.index) + "_0.json")
      else:
        self.save(os.path.join(save_progress_dir, str(self.index) + "_0.pkl"))
        self.last_prog_file = os.path.join(save_progress_dir, 
          str(self.index) + "_0.pkl")
  
  def check_objectives(self):
    """Raises an error if the optimizer needs gradients that one of the
    objectives does not support, or cannot be used with several objectives in
    a step, before anything is simulated or trained."""
    optimizer_config = self.configs[0]['aso_params']['optimizer']
    optimizer_cls = registry.get_optimizer_class(optimizer_config['name'])
    for profiles in optimizer_config.get('acq_profiles', []):
      profiles = self.as_list(profiles)
      if len(profiles) == 0:
        raise ValueError('An entry of acq_profiles has no objectives')
      if len(profiles) > 1 and optimizer_cls is not None and not (
        optimizer_cls.supports_avoid):
        raise ValueError(f'The {optimizer_cls.__name__} optimizer cannot '
          'avoid the structures suggested for other objectives, so it only '
          'supports one objective in each step')
      for profile in profiles:
        objective_cls = registry.get_objective_class(profile['name'])
        if optimizer_cls is not None and objective_cls is not None:
          optimizer_cls.check_objective(objective_cls)

  @staticmethod
  def as_list(profiles):
    """The objectives of an entry of acq_profiles, which is the profile of an
    objective, {'name': ..., 'args': ...}, or a list of them."""
    return [profiles] if isinstance(profiles, dict) else list(profiles)

  def profile_at(self, profiles, switches, stepi):
    """The entry of profiles used when the dataset has stepi structures."""
    return profiles[np.searchsorted(-np.array(switches),
      -(self.configs[0]['aso_params']['max_forward_calls'] - stepi))]

  def objective_profiles(self, stepi):
    """The profiles of the objectives of the step that starts with stepi
    structures in the dataset, only the first ones if there are fewer
    simulations left than objectives."""
    aso_params = self.configs[0]['aso_params']
    profiles = self.as_list(self.profile_at(
      aso_params['optimizer']['acq_profiles'],
      aso_params['optimizer']['switch_acq_profiles'], stepi))
    return profiles[:max(1, aso_params['max_forward_calls'] - stepi)]

  def optimizer_args(self, stepi):
    """The arguments of the optimizer's run, and the opt_profile of this
    step, which are passed together."""
    optimizer_config = self.configs[0]['aso_params']['optimizer']
    return optimizer_config['args'], self.profile_at(
      optimizer_config['opt_profiles'],
      optimizer_config['switch_opt_profiles'], stepi)

  def optimize(self, print_mismatches = True, save_progress_dir = None, 
    predict_target = False, new_structure_predict = False, 
    sbatch_template = None, max_sim_calls = 5, model_params_file = None):
    """Until the dataset has max_forward_calls structures: trains the models,
    optimizes each of the objectives of the step in turn with them (see
    opt_step), and simulates the best structure of each at the same time (see
    update_first_successful). max_sim_calls is the number of structures
    suggested for each objective, tried in order until one succeeds."""
    try:
      if model_params_file != None:
        self.model_params_file = model_params_file

      if print_mismatches:
        print(self.dataset.mismatches)

      while len(self.dataset.structures) < self.configs[0]['aso_params'][
        'max_forward_calls']:
        i = len(self.dataset.structures)

        if self.model_params_file == 'None' or int(
          self.model_params_file.split('.')[0].split('_')[-1]) < len(
          self.dataset.structures):
          # Up to max_sim_calls structures for each objective
          if sbatch_template is None:
            if self.sbatch:
              raise ValueError('ActiveLearning was created with sbatch = '
                'True, so optimize needs an sbatch_template')
            new_structures = self.opt_step(predict_target = predict_target,
              save_file = None, n_structures = max_sim_calls)
            predictions = self.suggestion_predictions
            optimizer_logs = self.step_optimizer_logs
          else:
            new_structures = self.opt_step_sbatch(sbatch_template, i,
              n_structures = max_sim_calls)
            predictions = load_predictions(self.model_params_file)
            optimizer_logs = load_optimizer_logs(self.model_params_file)
          #print(new_structure)
          #for ensemble_i in range(len(metrics)):
          #  print(metrics[ensemble_i]['val_error'])
        else:
          new_structures = load_structures(self.model_params_file)
          predictions = load_predictions(self.model_params_file)
          optimizer_logs = load_optimizer_logs(self.model_params_file)

        self.update_first_successful(new_structures, predictions,
          optimizer_logs)

        #if new_structure_predict:
          #with torch.inference_mode():
          #  self.new_structure_predictions.append(self.model.predict(
          #    new_structure, 
          #    mask = self.dataset.simfunc.mask).cpu().numpy())

        if print_mismatches:
          print(self.dataset.mismatches[-1])

        # The index of the last structure added
        last = len(self.dataset.structures) - 1

        gc.collect()
        torch.cuda.empty_cache()
        
        if save_progress_dir is not None:
          if self.verbosity == 0 or self.verbosity == 0.5:
            self.save(os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(last) + ".json"))
            self.last_prog_file = os.path.join(save_progress_dir, 
              str(self.index) + "_" + str(last) + ".json")
            prev_progress_file = os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(i - 1) + ".json")
          else:
            self.save(os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(last) + ".pkl"))
            self.last_prog_file = os.path.join(save_progress_dir, 
              str(self.index) + "_" + str(last) + ".pkl")
            prev_progress_file = os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(i - 1) + ".pkl")
          if os.path.exists(prev_progress_file):
            os.remove(prev_progress_file)
    except Exception as err:
      self.traceback = format_exc()
      self.error = err
      print(self.traceback)
      print(self.error)

  def update_first_successful(self, new_structures, predictions = None,
    optimizer_logs = None):
    """Simulates the structures of each objective, a list of lists, in order,
    adding the first one of each whose simulation succeeds to the dataset,
    with its prediction (if given, for each of the structures), which
    calibrates the uncertainty of the next steps. The objectives are simulated
    at the same time if the dataset can (see KFoldsDataset.update_batch).
    Raises an ASOSimulationException if none of the objectives had a
    structure that succeeded.

    optimizer_logs, if given, one for each objective, are added to those of
    the previous steps, with 'simulated', the position in the objective's
    structures of the one added, and 'index', its index in the dataset (both
    None if none was)."""
    optimizer_config = self.configs[0]['aso_params']['optimizer']
    optimizer_cls = registry.get_optimizer_class(optimizer_config['name'])
    args, opt_profile = self.optimizer_args(len(self.dataset.structures))
    def redundant(structure, others):
      return optimizer_cls.redundant(structure, others, **{**args,
        **opt_profile})

    if hasattr(self.dataset, 'update_batch'):
      # The structures of a single objective were already told apart by the
      # optimizer
      added = self.dataset.update_batch(new_structures, redundant = redundant
        if len(new_structures) > 1 else None)
    else:
      added = self.update_in_turn(new_structures, redundant)

    for n, result in enumerate(added):
      position, index = (None, None) if result is None else result
      if result is None:
        print(f'WARNING: no structure of objective {n + 1} of {len(added)} '
          'was simulated', flush = True)
      elif predictions is not None and hasattr(self.dataset,
        'record_prediction'):
        self.dataset.record_prediction(predictions[n][position], index)
      if optimizer_logs is not None and optimizer_logs[n] is not None:
        self.optimizer_logs.append({**optimizer_logs[n], 'index': index,
          'simulated': position})
    if all(result is None for result in added):
      raise ASOSimulationException("Max sim calls exceeded")

  def update_in_turn(self, new_structures, redundant):
    """KFoldsDataset.update_batch, one simulation at a time, for datasets that
    only add one structure at a time."""
    tried = []
    added = []
    for structures in new_structures:
      result = None
      for j, structure in enumerate(structures):
        if len(new_structures) > 1 and redundant(structure, tried):
          continue
        tried.append(structure)
        try:
          self.dataset.update(structure)
          result = (j, len(self.dataset.structures) - 1)
          break
        except ASOSimulationException:
          print(f'Simulation of suggested structure {j + 1} of '
            f'{len(structures)} failed')
      added.append(result)
    return added

  def read_opt_step_sbatch(self, file):
    new_structures = load_structures(file)
    self.model_params_file = file
    self.update_first_successful(new_structures, load_predictions(file),
      load_optimizer_logs(file))

  def opt_step_sbatch(self, sbatch_template, stepi, n_structures = 1):
    # The GPU job always retrains because it starts without trained models
    with open(sbatch_template, 'r') as file:
      sbatch_data = file.read()
    job_name = int(time.time()) % 604800
    sbatch_data = sbatch_data.replace('##INDEX##', str(self.index))
    sbatch_data = sbatch_data.replace('##PROG_FILE##', self.last_prog_file)
    sbatch_data = sbatch_data.replace('##MODEL_PARAMS_FILE##',
      self.model_params_file)
    sbatch_data = sbatch_data.replace('##JOB_NAME##', str(job_name))
    sbatch_data = sbatch_data.replace('##N_STRUCTURES##', str(n_structures))
    new_job_file = f'gpu_job_{self.index}.sbatch'
    with open(new_job_file, 'w') as file:
      file.write(sbatch_data)

    try:
      subprocess.check_output(["sbatch", f"{new_job_file}"])
    except subprocess.CalledProcessError as e:
      print(e.output)
    
    done_file = f"DONE_{self.index}"
    finished = False
    while not finished:
      time.sleep(30)
      if os.path.isfile(done_file):
        finished = True
        os.remove(done_file)

    gpu_job_file = f"gpu_job_{self.index}_{stepi}.json"
    new_structures = load_structures(gpu_job_file)

    self.model_params_file = gpu_job_file
    # That of the previous step, which added up to one structure for each of
    # its objectives
    most = max(len(self.as_list(profiles)) for profiles in self.configs[0][
      'aso_params']['optimizer']['acq_profiles'])
    for previ in range(stepi - most, stepi):
      prev_gpu_file = f"gpu_job_{self.index}_{previ}.json"
      if os.path.exists(prev_gpu_file):
        os.remove(prev_gpu_file)
    return new_structures

  def opt_step(self, predict_target = False, save_file = None, retrain = True,
    n_structures = 1):
    """Returns a list for each objective of the step (see
    objective_profiles) of up to n_structures suggested structures, best
    first. The optimizer is run for one objective after another, with the same
    models and arguments (so a time_limit is for each), and is told to avoid
    the best structure of each objective before, the ones that are simulated
    unless they fail.

    The predictions for the structures are kept in suggestion_predictions, and
    saved in save_file. The optimizer's logs, one for each objective, if it
    made them (e.g. USPEX with save_log in its args), are kept in
    step_optimizer_logs, with 'objective', the position of the objective, and
    'step', a summary of the step (see step_log), and saved in save_file; the
    logs of all the steps are saved in the progress file (with verbosity 0)
    as 'optimizer_logs'. Its structure_log, if it made one (e.g. USPEX with
    save_structure_log in its args), is saved in a file of its own (see
    save_structure_log).

    After training, the uncertainty of the ensembles is calibrated (see
    CalibratedEnsemble.calibrate), with the optional settings
    aso_params['calibration']: n_samples (default 32), the number of new
    samples the prior is computed on, and n_prior (default 5), the number of
    previous suggestions the prior counts as."""
    stepi = len(self.dataset.structures)
    # Wall time of each part of the step, for the logs
    seconds = {}
    t_part = time.perf_counter()
    samples = []
    n_samples = self.configs[0]['aso_params'].get('calibration', {}).get(
      'n_samples', 32)

    if retrain:
      train_profile = self.configs[0]['aso_params']['model']['profiles'][
        np.searchsorted(-np.array(
          self.configs[0]['aso_params']['model']['switch_profiles']), 
          -(self.configs[0]['aso_params']['max_forward_calls'] - stepi))]
      
      for i in range(len(self.models)):
        model_err, metrics, model_params = self.models[i].train(
          self.dataset, i, **(train_profile))
        self.model_params[i] = model_params
        self.model_errs[i].append(model_err)
        self.model_metrics[i].append(metrics)
      seconds['train'] = time.perf_counter() - t_part
      t_part = time.perf_counter()

      ensembles = [model for model in self.models if isinstance(model,
        CalibratedEnsemble)]
      if ensembles:
        calibration = self.configs[0]['aso_params'].get('calibration', {})
        # The prior comes from the test set, if there is one
        samples = [] if len(self.dataset.test_indices) > 0 else fresh_samples(
          self.sampler, self.dataset, n_samples)
        for model in ensembles:
          model.calibrate(self.dataset, samples,
            n_prior = calibration.get('n_prior', 5))
      seconds['calibrate'] = time.perf_counter() - t_part

      #if not (self.target_structure is None) and predict_target:
      #  with torch.inference_mode():
      #    self.target_predictions.append(self.model.predict(
      #      self.target_structure, 
      #      mask = self.dataset.simfunc.mask).cpu().numpy())

    acq_profiles = self.objective_profiles(stepi)
    args, opt_profile = self.optimizer_args(stepi)
    optimizer_cls = registry.get_optimizer_class(
      self.configs[0]['aso_params']['optimizer']['name'])

    new_structures = []
    self.suggestion_predictions = []
    self.step_optimizer_logs = []
    for n, acq_profile in enumerate(acq_profiles):
      if len(acq_profiles) > 1:
        print(f'Objective {n + 1} of {len(acq_profiles)}: '
          f'{acq_profile["name"]}', flush = True)
      objective_cls = registry.get_objective_class(acq_profile['name'])
      objective = objective_cls(**(acq_profile['args']), )
      if objective.needs_samples and len(samples) == 0:
        samples = fresh_samples(self.sampler, self.dataset, n_samples)
      objective.setup(self.dataset, models = self.models, samples = samples)

      # Only given to the optimizers that support it (see check_objectives)
      avoid = {'avoid': [structures[0] for structures in new_structures
        if len(structures) > 0]} if n > 0 else {}
      optimizer = optimizer_cls()
      t_part = time.perf_counter()
      structures, obj_values = optimizer.run(self.models,
        self.dataset, objective, self.sampler, self.opt_constraints,
        N = n_structures, energy_model = self.energy_model, **avoid,
        **args, **opt_profile)
      new_structures.append(structures)
      # One entry for each objective of each step
      self.opt_obj_values.append(obj_values)
      step_log = self.step_log(acq_profile, {**seconds,
        'optimize': time.perf_counter() - t_part},
        objective.scales()) if (optimizer.log
        is not None or optimizer.structure_log is not None) else None
      optimizer_log = None if optimizer.log is None else {
        'index': None, 'objective': n, **optimizer.log, 'step': step_log}
      if optimizer.structure_log is not None:
        structure_log_file = self.save_structure_log({
          **optimizer.structure_log, 'step': np.array(json.dumps(step_log))},
          stepi, n if len(acq_profiles) > 1 else None)
        if optimizer_log is not None:
          optimizer_log['structure_log_file'] = structure_log_file
      self.step_optimizer_logs.append(optimizer_log)
      self.suggestion_predictions.append(predict_suggestions(self.models,
        self.dataset, structures))

      # The memory of this run, before the next
      del optimizer
      gc.collect()
      torch.cuda.empty_cache()

    if not (save_file is None):
      split_save_file = save_file.split('.')
      save_file = split_save_file[0] + '_' + str(len(
        self.dataset.structures)) + '.' + split_save_file[1]
      model_params = []
      for i in range(len(self.model_params)):
        ind_model_params = []
        for j in range(len(self.model_params[i])):
          model_dict = {}
          state_dict = self.model_params[i][j]
          for param_tensor in state_dict:
            model_dict[param_tensor] = state_dict[param_tensor].detach().cpu(
              ).tolist()
          ind_model_params.append(model_dict)
        model_params.append(model_dict)
      res = {'index': self.index,
            'structures': [[s.as_dict() for s in structures]
              for structures in new_structures],
            'predictions': self.suggestion_predictions,
            'model_params': model_params,
            'obj_values': [[] if x is None else x.tolist(
              ) for x in self.opt_obj_values],
      }
      if any(log is not None for log in self.step_optimizer_logs):
        res['optimizer_logs'] = self.step_optimizer_logs
      with open(save_file, "w") as file: 
        json.dump(res, file)

    return new_structures

  def step_log(self, acq_profile, seconds, objective_scales = None):
    """A summary of the step for the optimizer's logs, in JSON types: the
    lowest mismatch of the dataset for each simulation, the held-out error and
    calibration of each model (see CalibratedEnsemble.calibration; None if
    not known), the objective's profile and the parameters it set from the
    data (see BaseObjective.scales; None if none), the wall times, the GPU and the
    version of the code. The optimizer's settings are in its log."""
    def finite(x):
      return float(x) if x is not None and np.ndim(x) == 0 and np.isfinite(
        x) else None
    calibrations = [getattr(model, 'calibration', None)
      for model in self.models]
    return {'n_structures': len(self.dataset.structures),
      'best_mismatch': [finite(np.nanmin(np.array(m, dtype = float)))
        for m in self.dataset.mismatches],
      'model_error': [finite(errs[-1]) if len(errs) > 0 else None
        for errs in self.model_errs],
      'calibration': [None if c is None else {key: finite(value)
        for key, value in c.items()} for c in calibrations],
      'acq_profile': acq_profile,
      'objective_scales': objective_scales,
      'seconds': {key: round(t, 3) for key, t in seconds.items()},
      'gpu': torch.cuda.get_device_name() if torch.cuda.is_available(
        ) else None,
      'code': code_version()}

  def save_structure_log(self, arrays, stepi, objective = None):
    """Saves the arrays of an optimizer's structure_log in
    structure_log_{index}_{stepi}.npz, compressed, in the directory of the
    last progress file (the working directory if there is none), where stepi
    is the number of structures in the dataset at the start of the step, or in
    structure_log_{index}_{stepi}_{objective}.npz, with the position of the
    objective, if there are several objectives in the step. Returns the name
    of the file, or None if it could not be written, which does not stop the
    optimization."""
    name = f'structure_log_{self.index}_{stepi}' + ('' if objective is None
      else f'_{objective}') + '.npz'
    path = os.path.join(os.path.dirname(self.last_prog_file or ''), name)
    try:
      # Written under another name first, so a job that is stopped does not
      # leave an incomplete log
      with open(path + '.tmp', 'wb') as file:
        np.savez_compressed(file, **arrays)
      os.replace(path + '.tmp', path)
    except OSError as e:
      print(f'WARNING: the structure log {path} could not be saved: {e}',
        flush = True)
      return None
    print(f'Saved the structure log {path} '
      f'({os.path.getsize(path) / 1e6:.1f} MB)', flush = True)
    return name

  def save(self, filename, additional_data = {}):
    if self.verbosity == 0:
      model_params = []
      if self.model_params is not None:
        for i in range(len(self.model_params)):
          model_dict = {}
          state_dict = self.model_params[i]
          if state_dict is not None:
            for param_tensor in state_dict:
              model_dict[param_tensor] = state_dict[param_tensor].detach().cpu(
                ).tolist()
          model_params.append(model_dict)

      res = {'index': self.index,
            'dataset': self.dataset.toJSONDict(
              save_structures = self.save_structures),
            'model_params': model_params,
            'obj_values': [[] if x is None else x.tolist(
              ) for x in self.opt_obj_values],
            'configs': self.configs,
      }
      if self.optimizer_logs:
        res['optimizer_logs'] = self.optimizer_logs
      with open(filename, "w") as file: 
        try:
          json.dump(res, file)
        except:
          print(res)
          raise NotImplementedError
    elif self.verbosity == 1:
      res = {'index': self.index,
            'dataset': self.dataset.toJSONDict(),
            'model_params': self.model_params, # this probably doesn't work as of now
            'error': self.error,
            'traceback': self.traceback}
      with open(filename, "w") as file:
        json.dump(res, file)
