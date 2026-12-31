from activestructopt.common.registry import registry
from activestructopt.dataset.base import BaseDataset
from activestructopt.simulation.base import BaseSimulation, ASOSimulationException
from activestructopt.sampler.base import BaseSampler
from pymatgen.core.structure import IStructure, Structure
import numpy as np
import copy
import os
import shutil
import time

@registry.register_dataset("KFoldsDataset")
class KFoldsDataset(BaseDataset):
  def __init__(self, simulations: list[BaseSimulation], sampler: BaseSampler, 
    initial_structure: IStructure, targets, config, N = 100, split = 1.0, 
    k = 5, seed = 0, progress_dict = None, max_sim_calls = 5, sim_time_limit = 60 * 180,
    garbage_collect = True, **kwargs) -> None:
    """split: the fraction of the N initial structures used for training and
    validation. The rest, none by default, are a test set, which is not needed
    to calibrate the uncertainty of the ensembles (see
    model/calibration.py), except by GNNEnsemble."""
    np.random.seed(seed)
    self.config = config
    self.targets = targets
    self.initial_structure = initial_structure
    self.start_N = N
    self.N = N
    self.k = k
    self.simfuncs = simulations
    # Seconds to wait for each stage of a simulation (see
    # BaseSimulation.stage), or None to wait indefinitely
    self.sim_time_limit = sim_time_limit
    # Whether to let simulations delete their files once they are no longer
    # needed (e.g. failed or non-best EXAFS run folders, see gc_folders)
    self.garbage_collect = garbage_collect
    # The predictions made for the structures suggested by the optimizer,
    # before they were simulated (see record_prediction)
    self.predictions = []

    if progress_dict is None:
      self.structures = [initial_structure.copy(
        ) if i == 0 else sampler.sample() for i in range(self.N)]
      
      self.ys = [[None for _ in range(self.N)] for _ in range(len(
        self.simfuncs))]
      self.mismatches = [[np.nan for _ in range(len(self.structures)
        )] for _ in range(len(self.simfuncs))]

      # The folder of the simulation of each structure, for each of the
      # simulations: None if it has none or it was deleted
      self.folders = [[None for _ in range(self.N)] for _ in range(len(
        self.simfuncs))]

      y_promises = [[copy.deepcopy(self.simfuncs[j]
        ) for _ in self.structures] for j in range(len(self.simfuncs))]
      for i, s in enumerate(self.structures):
        time.sleep(5)
        for j in range(len(self.simfuncs)):
          y_promises[j][i].get(s, group = True, separator = ' ')

      sim_calls = [1 for _ in range(self.N)]
      sim_timers = [0 for _ in range(self.N)]
      sim_stages = [None for _ in range(self.N)]
      while self.sims_incomplete():
        for i in range(self.N):
          if self.sims_incomplete(s = i):
            sim_timers[i] += 30
            try:
              for j in range(len(self.simfuncs)):
                if self.ys[j][i] is None:
                  if y_promises[j][i].check_done():
                    self.ys[j][i] = y_promises[j][i].resolve()
                    self.mismatches[j][i] = y_promises[j][i].get_mismatch(
                      self.ys[j][i], targets[j])
                    if not np.isfinite(self.mismatches[j][i]):
                      raise ASOSimulationException('NaN Mismatch')
                    self.folders[j][i] = self.sim_folder(y_promises[j][i])
                    self.gc_folders()
                  elif self.stages([y_promises[l][i] for l in range(len(
                    self.simfuncs))]) != sim_stages[i]:
                    sim_stages[i] = self.stages([y_promises[l][i]
                      for l in range(len(self.simfuncs))])
                    sim_timers[i] = 0
                  elif self.time_limit_exceeded(sim_timers[i]):
                    raise ASOSimulationException('Simulation exceeded time limit')
            except ASOSimulationException as e:
              if sim_calls[i] < max_sim_calls:
                # resample and try again
                print(f'retrying structure {i}')
                print(f'exception: {e}')
                self.structures[i] = sampler.sample()
                for j in range(len(self.simfuncs)):
                  self.ys[j][i] = None
                  self.mismatches[j][i] = np.nan
                  self.folders[j][i] = None
                  self.gc_sim(y_promises[j][i])
                  y_promises[j][i] = copy.deepcopy(self.simfuncs[j])
                  time.sleep(5)
                  y_promises[j][i].get(self.structures[i], group = True, 
                    separator = ' ')
                sim_calls[i] += 1
                sim_timers[i] = 0
              else:
                raise RuntimeError(f"Max simulation calls reached for structure {i}")
        time.sleep(30)

      structure_indices = np.random.permutation(np.arange(1, self.N))
      trainval_indices = structure_indices[:int(np.round(split * self.N) - 1)]
      trainval_indices = np.append(trainval_indices, [0])
      self.kfolds = np.array_split(trainval_indices, self.k)
      for i in range(self.k):
        self.kfolds[i] = self.kfolds[i].tolist()

      self.test_indices = structure_indices[int(np.round(split * self.N) - 1):]
    else:
      self.start_N = progress_dict['start_N']
      self.N = progress_dict['N']
      self.structures = [Structure.from_dict(
        s) for s in progress_dict['structures']]
      pd_ys = progress_dict['ys']
      for i in range(len(pd_ys)):
        for j in range(len(pd_ys[i])):
          pd_ys[i][j] = np.array(pd_ys[i][j])
      self.ys = pd_ys
      self.kfolds = progress_dict['kfolds']
      self.test_indices = np.array(progress_dict['test_indices'],
        dtype = int)
      self.mismatches = progress_dict['mismatches']
      # Not in files written before the predictions were recorded
      self.predictions = progress_dict.get('predictions', [])
      # Not in files written before the folders were recorded, whose folders
      # are then never deleted
      self.folders = progress_dict.get('folders', [[None] * len(m)
        for m in self.mismatches])

  def gc_sim(self, y_promise):
    """Lets a simulation that is not in the dataset delete its files."""
    if self.garbage_collect and self.sim_folder(y_promise) is not None:
      y_promise.garbage_collect(False)

  def sim_folder(self, y_promise):
    """The absolute path of the folder of a simulation that was started, None
    if it has none."""
    folder = getattr(y_promise, 'folder', None)
    return None if folder is None else os.path.abspath(folder)

  def gc_folders(self):
    """Deletes the folders of the structures of the dataset, except, for each
    simulation, that of the lowest mismatch. Only folders recorded with a
    structure are deleted, so simulations still running, and other files in
    the same place, are not affected. Deleted ones are no longer recorded, as
    a later simulation may use the same name."""
    if not self.garbage_collect:
      return
    for folders, mismatches in zip(self.folders, self.mismatches):
      if not np.isfinite(mismatches).any():
        continue
      best = int(np.argmin(np.where(np.isfinite(mismatches), mismatches,
        np.inf)))
      for i, folder in enumerate(folders):
        if folder is not None and i != best:
          if os.path.isdir(folder):
            shutil.rmtree(folder)
          folders[i] = None

  def stages(self, y_promises):
    """The stage each of the simulations of a structure is in."""
    return [getattr(y_promise, 'stage', 0) for y_promise in y_promises]

  def time_limit_exceeded(self, sim_timer):
    return self.sim_time_limit is not None and sim_timer > self.sim_time_limit

  def update(self, new_structure: IStructure):
    if self.update_batch([[new_structure]])[0] is None:
      raise ASOSimulationException('The simulation of the structure failed')

  def update_batch(self, suggestions, redundant = None):
    """Simulates suggestions, a list of lists of structures (one for each
    objective, best first), and adds the first structure of each list whose
    simulation succeeds to the dataset. The simulations of different lists run
    at the same time, and those of a list one after another, each only if the
    one before failed.

    redundant(structure, others), if given, is whether structure is too similar
    to one of others: a structure is skipped if it is to one already tried
    from any of the lists.

    They are added once all are done, in a random order: each goes to the next
    fold in turn, so in the order of the lists, those of one objective would
    always go to the same folds if the numbers of objectives and folds share a
    factor. The order only depends on the size of the dataset, and the global
    random state is not used, as it is the same each time a run is resumed.

    Returns, for each list, the position in it of the structure added and its
    index in the dataset, or None if there is none."""
    M = len(self.simfuncs)
    tried = []
    positions = [-1] * len(suggestions)
    # The simulations of the structure of each list being simulated: the
    # promises, their stages, spectra, mismatches and seconds waited in these
    # stages (None if none is)
    running = [None] * len(suggestions)
    done = {}

    def fail(n, error):
      print(f'Simulation of structure {positions[n] + 1} of '
        f'{len(suggestions[n])} of list {n + 1} of {len(suggestions)} failed: '
        f'{error}', flush = True)
      for y_promise in running[n]['promises']:
        self.gc_sim(y_promise)
      running[n] = None

    def start(n):
      """Starts the next structure of list n that can be, if any."""
      while running[n] is None and positions[n] + 1 < len(suggestions[n]):
        positions[n] += 1
        structure = suggestions[n][positions[n]]
        if redundant is not None and redundant(structure, tried):
          print(f'Structure {positions[n] + 1} of {len(suggestions[n])} of '
            f'list {n + 1} of {len(suggestions)} skipped: similar to one '
            'already tried', flush = True)
          continue
        if len(tried) > 0:
          time.sleep(5)
        tried.append(structure)
        running[n] = {'promises': [], 'ys': [None] * M,
          'mismatches': [None] * M, 'stages': None, 'timer': 0}
        try:
          for j in range(M):
            y_promise = copy.deepcopy(self.simfuncs[j])
            running[n]['promises'].append(y_promise)
            y_promise.get(structure)
        except ASOSimulationException as e:
          fail(n, e)

    def check(n):
      """Collects the simulations of list n that are done."""
      sim = running[n]
      try:
        for j in range(M):
          if sim['ys'][j] is None and sim['promises'][j].check_done():
            y = sim['promises'][j].resolve()
            sim['mismatches'][j] = self.simfuncs[j].get_mismatch(y,
              self.targets[j])
            sim['ys'][j] = y
        if all(y is not None for y in sim['ys']):
          done[n] = sim
          running[n] = None
        elif self.stages(sim['promises']) != sim['stages']:
          sim['stages'] = self.stages(sim['promises'])
          sim['timer'] = 0
        elif self.time_limit_exceeded(sim['timer']):
          raise ASOSimulationException('Simulation exceeded time limit')
      except ASOSimulationException as e:
        fail(n, e)
        start(n)

    for n in range(len(suggestions)):
      start(n)
    while any(sim is not None for sim in running):
      for n in range(len(suggestions)):
        if running[n] is not None:
          check(n)
      if any(sim is not None for sim in running):
        time.sleep(30)
        for sim in running:
          if sim is not None:
            sim['timer'] += 30

    added = [None] * len(suggestions)
    order = np.random.default_rng(len(self.structures)).permutation(
      sorted(done))
    for n in order.tolist():
      self._add(suggestions[n][positions[n]], done[n])
      added[n] = (positions[n], len(self.structures) - 1)
    self.gc_folders()
    return added

  def _add(self, new_structure, sim):
    """Adds a structure and its finished simulations (see update_batch), to
    the next fold."""
    for j in range(len(self.simfuncs)):
      self.ys[j].append(sim['ys'][j])
      self.mismatches[j].append(sim['mismatches'][j])
      self.folders[j].append(self.sim_folder(sim['promises'][j]))

    fold = self.k - 1
    for i in range(self.k - 1):
      if len(self.kfolds[i]) < len(self.kfolds[i + 1]):
        fold = i
        break

    self.structures.append(new_structure)
    self.kfolds[fold].append(len(self.structures) - 1)
    self.N += 1

  def record_prediction(self, prediction, index = None):
    """Records the prediction (see model.calibration.predict_suggestions)
    made for the structure of the dataset with this index (by default the last
    one added), before it was simulated, for the calibration of the
    uncertainty."""
    self.predictions.append({'index': len(self.structures) - 1 if (
      index is None) else index, **prediction})

  def toJSONDict(self, save_structures = True):
    ys_to_save = self.ys
    for i in range(len(ys_to_save)):
      for j in range(len(ys_to_save[i])):
        if not isinstance(ys_to_save[i][j], list):
          ys_to_save[i][j] = ys_to_save[i][j].tolist()
    return {
      'start_N': self.start_N,
      'N': self.N,
      'structures': [s.as_dict() for s in self.structures] if (
        save_structures) else self.structures[np.argmin(self.mismatches
        )].as_dict(),
      'ys': ys_to_save,
      'kfolds': self.kfolds,
      'test_indices': [t.tolist() for t in self.test_indices],
      'mismatches': self.mismatches,
      'folders': self.folders,
      'predictions': self.predictions
    }

  def sims_incomplete(self, s = None):
    for i in range(len(self.ys)):
      if s is None:
        for j in range(len(self.ys[i])):
          if type(self.ys[i][j]) == type(None):
            return True
      else:
        if type(self.ys[i][s]) == type(None):
          return True
    return False
