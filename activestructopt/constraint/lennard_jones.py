from activestructopt.common.registry import registry
from activestructopt.constraint.base import BaseConstraint
from pymatgen.core.structure import IStructure
from pathlib import Path
import numpy as np

@registry.register_constraint("LennardJonesRepulsion")
class LennardJonesRepulsion(BaseConstraint):
  def __init__(self, scale = 40, buffer = 0.85,):
    try:
      import periodictable
    except ImportError as e:
      raise ImportError('Error loading periodictable') from e
    self.scale = scale
    self.buffer = buffer
    self.lj_rmins = np.genfromtxt(str(Path(__file__
      ).parent / 'lj_rmins.csv'), delimiter = ',') * self.buffer
    self.lj_rmins_t = None
    self.el_symbols = np.array([periodictable.elements[
      i].symbol for i in range(95)])

  def get_z(self, site):
    return np.argmax(self.el_symbols == site.species.elements[0].symbol)

  def soft_constraint(self, data, data_style = ""):
    if data_style == 'mdl':
      try:
        import torch
      except ImportError as e:
        raise ImportError('Error loading torch') from e
      if self.lj_rmins_t is None:
        self.lj_rmins_t = torch.tensor(self.lj_rmins, device = data.device)
      rmins = self.lj_rmins_t[(data.z[data.edge_index[0]] - 1), 
        (data.z[data.edge_index[1]] - 1)] 
      repulsions = torch.where(rmins > data.edge_weight, 
        torch.pow(rmins / data.edge_weight, 12), 1.0)
      return (torch.mean(repulsions) - 1) / self.scale
    elif data_style == 'mt':
      try:
        import torch
      except ImportError as e:
        raise ImportError('Error loading torch') from e
      # ORB's AtomGraphs has no .device attribute, so take it from a tensor
      if self.lj_rmins_t is None:
        self.lj_rmins_t = torch.tensor(self.lj_rmins,
          device = data.senders.device)
      edge_splitter = data.n_edge.to('cpu').detach().tolist()
      senders = torch.split(data.senders, edge_splitter)
      receivers = torch.split(data.receivers, edge_splitter)
      edge_weights = torch.split(torch.norm(data.edge_features['vectors'], dim = 1), 
        edge_splitter)

      to_return = [None for _ in range(len(senders))]

      for i in range(len(senders)):
        senders_z = data.atomic_numbers[senders[i]]
        receivers_z = data.atomic_numbers[receivers[i]]

        rmins = self.lj_rmins_t[(senders_z - 1), (receivers_z - 1)]
        repulsions = torch.where(rmins > edge_weights[i], 
          torch.pow(rmins / edge_weights[i], 12), 1.0)
        to_return[i] = (torch.mean(repulsions) - 1) / self.scale
      # A tensor, not a list, so adding it to another tensor keeps the gradient
      return torch.stack(to_return)
    elif data_style == 'pmg':
      repulsions = []
      for i in range(len(data)):
        for j in range(i, len(data)):
          rmin = self.lj_rmins[self.get_z(data.sites[i]) - 1, self.get_z(
            data.sites[j]) - 1]
          r = np.min([data.lattice.a, data.lattice.b, 
            data.lattice.c]) if i == j else data.sites[i].distance(
            data.sites[j])
          repulsions.append(max(0, (rmin / r) ** 12 - 1))
      return np.mean(repulsions) / self.scale
    else:
      raise NotImplementedError(f'Data style {data_style} not implemented')

  def max_overlap(self, data, data_style = 'mt'):
    """The largest rmin / r over the pairs of atoms (graph edges) of each
    structure in the batch data, shape (S,): above 1 if and only if some
    pair is closer than its (buffered) rmin, the test of hard_constraint,
    but batched on the device. Structures without edges give 0."""
    if data_style != 'mt':
      raise NotImplementedError(f'Data style {data_style} not implemented')
    try:
      import torch
    except ImportError as e:
      raise ImportError('Error loading torch') from e
    device = data.senders.device
    if self.lj_rmins_t is None:
      self.lj_rmins_t = torch.tensor(self.lj_rmins, device = device)
    r = torch.norm(data.edge_features['vectors'], dim = 1)
    rmins = self.lj_rmins_t[data.atomic_numbers[data.senders] - 1,
      data.atomic_numbers[data.receivers] - 1].to(r.dtype)
    n_edge = data.n_edge.to(device)
    graph = torch.repeat_interleave(torch.arange(len(n_edge),
      device = device), n_edge)
    return torch.zeros(len(n_edge), dtype = r.dtype, device = device
      ).scatter_reduce(0, graph, rmins / r, reduce = 'amax')

  def hard_constraint(self, structure: IStructure):
    for i in range(len(structure)):
      for j in range(i + 1, len(structure)):
        if structure.sites[i].distance(structure.sites[j]) < (self.lj_rmins[self.get_z(
          structure.sites[i]) - 1][self.get_z(structure.sites[j]) - 1]):
          return True
    return False
