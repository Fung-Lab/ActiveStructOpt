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
  """The suggested structures saved by ActiveLearning.opt_step (a single
  'structure' in files written before multiple suggestions)."""
  with open(file, 'rb') as f:
    data = json.load(f)
  if 'structures' in data:
    return [Structure.from_dict(s) for s in data['structures']]
  return [Structure.from_dict(data['structure'])]

def load_predictions(file):
  """The predictions for the suggested structures saved by
  ActiveLearning.opt_step (None in files written before they were saved)."""
  with open(file, 'rb') as f:
    return json.load(f).get('predictions')

def load_optimizer_log(file):
  """The optimizer's log saved by ActiveLearning.opt_step (None if it did not
  log)."""
  with open(file, 'rb') as f:
    return json.load(f).get('optimizer_log')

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
    # The log of the last opt_step's optimizer, if it made one (e.g. USPEX
    # with save_log), and those of all the steps, saved in the progress file
    self.optimizer_log = None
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
    objectives does not support, before anything is simulated or trained."""
    optimizer_config = self.configs[0]['aso_params']['optimizer']
    optimizer_cls = registry.get_optimizer_class(optimizer_config['name'])
    for profile in optimizer_config.get('acq_profiles', []):
      objective_cls = registry.get_objective_class(profile['name'])
      if optimizer_cls is not None and objective_cls is not None:
        optimizer_cls.check_objective(objective_cls)

  def optimize(self, print_mismatches = True, save_progress_dir = None, 
    predict_target = False, new_structure_predict = False, 
    sbatch_template = None, max_sim_calls = 5, model_params_file = None):
    try:
      if model_params_file != None:
        self.model_params_file = model_params_file

      if print_mismatches:
        print(self.dataset.mismatches)

      for i in range(len(self.dataset.structures), 
        self.configs[0]['aso_params']['max_forward_calls']):
        
        if self.model_params_file == 'None' or int(
          self.model_params_file.split('.')[0].split('_')[-1]) < len(
          self.dataset.structures):
          # Up to max_sim_calls structures, simulated in order until one
          # succeeds
          if sbatch_template is None:
            if self.sbatch:
              raise ValueError('ActiveLearning was created with sbatch = '
                'True, so optimize needs an sbatch_template')
            new_structures = self.opt_step(predict_target = predict_target,
              save_file = None, n_structures = max_sim_calls)
            predictions = self.suggestion_predictions
            optimizer_log = self.optimizer_log
          else:
            new_structures = self.opt_step_sbatch(sbatch_template, i,
              n_structures = max_sim_calls)
            predictions = load_predictions(self.model_params_file)
            optimizer_log = load_optimizer_log(self.model_params_file)
          #print(new_structure)
          #for ensemble_i in range(len(metrics)):
          #  print(metrics[ensemble_i]['val_error'])
        else:
          new_structures = load_structures(self.model_params_file)
          predictions = load_predictions(self.model_params_file)
          optimizer_log = load_optimizer_log(self.model_params_file)

        self.update_first_successful(new_structures, predictions,
          optimizer_log)

        #if new_structure_predict:
          #with torch.inference_mode():
          #  self.new_structure_predictions.append(self.model.predict(
          #    new_structure, 
          #    mask = self.dataset.simfunc.mask).cpu().numpy())

        if print_mismatches:
          print(self.dataset.mismatches[-1])

        gc.collect()
        torch.cuda.empty_cache()
        
        if save_progress_dir is not None:
          if self.verbosity == 0 or self.verbosity == 0.5:
            self.save(os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(i) + ".json"))
            self.last_prog_file = os.path.join(save_progress_dir, 
              str(self.index) + "_" + str(i) + ".json")
            prev_progress_file = os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(i - 1) + ".json")
          else:
            self.save(os.path.join(save_progress_dir, str(self.index
              ) + "_" + str(i) + ".pkl"))
            self.last_prog_file = os.path.join(save_progress_dir, 
              str(self.index) + "_" + str(i) + ".pkl")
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
    optimizer_log = None):
    """Simulates the structures in order, adding the first one whose
    simulation succeeds to the dataset, with its prediction (if given, one
    for each structure), which calibrates the uncertainty of the next
    steps. optimizer_log, if given, is added to optimizer_logs, with
    'simulated', the position in new_structures of the one added."""
    for j, new_structure in enumerate(new_structures):
      try:
        self.dataset.update(new_structure)
        if predictions is not None and hasattr(self.dataset,
          'record_prediction'):
          self.dataset.record_prediction(predictions[j])
        if optimizer_log is not None:
          self.optimizer_logs.append({**optimizer_log, 'simulated': j})
        return
      except ASOSimulationException:
        print(f'Simulation of suggested structure {j + 1} of '
          f'{len(new_structures)} failed')
    raise ASOSimulationException("Max sim calls exceeded")

  def read_opt_step_sbatch(self, file):
    new_structures = load_structures(file)
    self.model_params_file = file
    self.update_first_successful(new_structures, load_predictions(file),
      load_optimizer_log(file))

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
    prev_gpu_file = f"gpu_job_{self.index}_{stepi-1}.json"
    if os.path.exists(prev_gpu_file):
      os.remove(prev_gpu_file)
    return new_structures

  def opt_step(self, predict_target = False, save_file = None, retrain = True,
    n_structures = 1):
    """Returns a list of up to n_structures suggested structures, best
    first. The predictions for them are kept in suggestion_predictions, and
    saved in save_file. The optimizer's log, if it made one (e.g. USPEX with
    save_log in its args), is kept in optimizer_log, with 'index', the index
    in the dataset of the structure suggested, and 'step', a summary of the
    step (see step_log), and saved in save_file; the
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

    acq_profile = self.configs[0]['aso_params']['optimizer']['acq_profiles'][
        np.searchsorted(-np.array(
          self.configs[0]['aso_params']['optimizer']['switch_acq_profiles']), 
          -(self.configs[0]['aso_params']['max_forward_calls'] - stepi))]

    opt_profile = self.configs[0]['aso_params']['optimizer']['opt_profiles'][
        np.searchsorted(-np.array(
          self.configs[0]['aso_params']['optimizer']['switch_opt_profiles']), 
          -(self.configs[0]['aso_params']['max_forward_calls'] - stepi))]

    objective_cls = registry.get_objective_class(acq_profile['name'])
    objective = objective_cls(**(acq_profile['args']), )
    if objective.needs_samples and len(samples) == 0:
      samples = fresh_samples(self.sampler, self.dataset, n_samples)
    objective.setup(self.dataset, models = self.models, samples = samples)

    optimizer_cls = registry.get_optimizer_class(
      self.configs[0]['aso_params']['optimizer']['name'])

    optimizer = optimizer_cls()
    t_part = time.perf_counter()
    new_structures, obj_values = optimizer.run(self.models,
      self.dataset, objective, self.sampler, self.opt_constraints,
      N = n_structures, energy_model = self.energy_model,
      **(self.configs[0]['aso_params']['optimizer']['args']), **(opt_profile))
    self.opt_obj_values.append(obj_values)
    seconds['optimize'] = time.perf_counter() - t_part
    step_log = self.step_log(acq_profile, seconds,
      objective.scales()) if (optimizer.log
      is not None or optimizer.structure_log is not None) else None
    self.optimizer_log = None if optimizer.log is None else {
      'index': stepi, **optimizer.log, 'step': step_log}
    if optimizer.structure_log is not None:
      structure_log_file = self.save_structure_log({
        **optimizer.structure_log, 'step': np.array(json.dumps(step_log))},
        stepi)
      if self.optimizer_log is not None:
        self.optimizer_log['structure_log_file'] = structure_log_file
    self.suggestion_predictions = predict_suggestions(self.models,
      self.dataset, new_structures)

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
            'structures': [s.as_dict() for s in new_structures],
            'predictions': self.suggestion_predictions,
            'model_params': model_params,
            'obj_values': [[] if x is None else x.tolist(
              ) for x in self.opt_obj_values],
      }
      if self.optimizer_log is not None:
        res['optimizer_log'] = self.optimizer_log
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

  def save_structure_log(self, arrays, stepi):
    """Saves the arrays of an optimizer's structure_log in
    structure_log_{index}_{stepi}.npz, compressed, in the directory of the
    last progress file (the working directory if there is none), where stepi
    is the index in the dataset of the structure suggested. Returns the name
    of the file, or None if it could not be written, which does not stop the
    optimization."""
    name = f'structure_log_{self.index}_{stepi}.npz'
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
