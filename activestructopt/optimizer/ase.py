from activestructopt.common.dataloader import prepare_data_ase
from activestructopt.model.base import BaseModel
from activestructopt.dataset.base import BaseDataset
from activestructopt.objective.base import BaseObjective
from activestructopt.optimizer.base import BaseOptimizer
from activestructopt.sampler.base import BaseSampler
from activestructopt.constraint.base import BaseConstraint
from activestructopt.common.registry import registry
from pymatgen.core.structure import IStructure
from pymatgen.io.ase import AseAtomsAdaptor
import ase
from ase.optimize.basin import BasinHopping
import torch
import numpy as np

from ase.calculators.calculator import Calculator, all_changes
from ase.filters import FrechetCellFilter

class ASOTraj():
  def __init__(self, optimize_lattice):
    self.best_obj = np.inf
    self.best_structure = None
    self.optimize_lattice = optimize_lattice

  def __len__(self):
    return 0

  def write(self, atoms = None, **kwargs):
    if self.optimize_lattice:
      if atoms.filterobj.calc.results['energy'] < self.best_obj:
        self.best_structure = AseAtomsAdaptor().get_structure(atoms.filterobj.atoms)
        self.best_obj = atoms.filterobj.calc.results['energy']
    else:
      if atoms.atoms.calc.results['energy'] < self.best_obj:
        self.best_structure = AseAtomsAdaptor().get_structure(atoms.atoms)
        self.best_obj = atoms.atoms.calc.results['energy']

class ASOCalc(Calculator):
  def __init__(self, model, dataset, objective, target, device, 
    constraints, **kwargs):
    self.implemented_properties = ['energy', 'energies', 'forces', 'stress']
    Calculator.__init__(self, **kwargs)
    self.model = model
    self.dataset = dataset
    self.device = device
    self.objective = objective
    self.target = target
    self.constraints = constraints

  def calculate(self, atoms = None, properties = ['energy'],
                system_changes = all_changes):
    Calculator.calculate(self, atoms, properties, system_changes)

    data = [prepare_data_ase(self.atoms, self.dataset.config, pos_grad = True, 
      cell_grad = True, device = self.device, preprocess = True)]

    predictions = self.model.predict(data, prepared = True, 
      mask = self.dataset.simfunc.mask)

    _, obj_total = self.objective.get(predictions, self.target, 
      device = self.device, N = 1)
    
    for constraint in self.constraints:
      obj_total = obj_total + constraint.soft_constraint(data[0], data_style = 'mdl')

    grads = torch.autograd.grad(obj_total, [data[0].pos, data[0].cell]) 

    self.results['energy'] = obj_total.item()
    self.results['energies'] = np.ones(len(atoms)) * (obj_total.item() / len(atoms))
    self.results['forces'] = -grads[0].squeeze(0).detach().cpu().numpy()
    self.results['stress'] = grads[1].squeeze(0).detach().cpu().numpy()

@registry.register_optimizer("ASE")
class ASE(BaseOptimizer):
  uses_gradients = True

  def __init__(self) -> None:
    pass

  def run(self, model: BaseModel, dataset: BaseDataset, 
    objective: BaseObjective, sampler: BaseSampler, constraints: list[BaseConstraint], 
    starts = 128, iters_per_start = 100, optimizer = "FIRE",
    optimizer_args = {}, optimize_atoms = True, 
    optimize_lattice = False, N = 1,
    **kwargs) -> list[IStructure]:
    self.check_objective(objective)
    if N != 1:
      raise NotImplementedError('ASE optimizer only suggests N = 1 structure')

    starting_structures = [dataset.structures[j].copy(
      ) if j < dataset.N else sampler.sample(
      ) for j in range(starts)]
  
    device = model.device
    nstarts = len(starting_structures)
    best_obj = np.inf
    best_struct = None
    target = torch.tensor(dataset.target, device = device)
    
    for j in range(nstarts):
      ase_crystal = AseAtomsAdaptor().get_atoms(starting_structures[j])
      ase_crystal.calc = ASOCalc(model, dataset, objective, 
        target, device, constraints)
      if optimize_lattice:
        ase_crystal = FrechetCellFilter(ase_crystal)
      traj = ASOTraj(optimize_lattice)
      if optimizer == 'BasinHopping':
        dyn = BasinHopping(ase_crystal, trajectory = traj, **optimizer_args)
        dyn.run(steps = iters_per_start)
      else: 
        dyn = getattr(ase.optimize, optimizer)(ase_crystal, trajectory = traj)
        dyn.run(steps = iters_per_start, **optimizer_args)
      if traj.best_obj < best_obj:
        best_struct = traj.best_structure
        best_obj = traj.best_obj
    
    return [best_struct], None