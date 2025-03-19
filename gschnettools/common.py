from gschnettools.utils import bond_order_to_string, create_desc_gen
import numpy as np

from typing import Generator, Tuple, Union, Any, Optional, List
from numpy.typing import ArrayLike
from ase.db.core import Database

class AnalysisCore:
    def __init__(self, elements: List[str], max_bond: int=4, max_ring: int=8, chunksize: int=100,
                 exclude: Union[List[str], None]=None, verbose: bool=False):
        self.implemented_elements = elements
        self.max_bond = max_bond
        self.implemented_bond_orders = [i for i in range(1, max_bond+1)]
        self.implemented_bond_orders_string = [bond_order_to_string(i) for i in self.implemented_bond_orders]
        self.max_ring = max_ring
        self.implemented_ring_counts = [i for i in range(3, max_ring+1)]
        self.implemented_properties = [
            'natoms',
            'nbonds_and_nrings',
            'aromaticity',
            'SMILES',
            'InChI'
        ]
        if exclude is not None:
            self.exclude = exclude
            for prop in exclude:
                if prop in self.implemented_properties:
                    try:
                        self.implemented_properties.remove(prop)
                    except ValueError:
                        pass
        else:
            self.exclude = []
        self.chunksize = chunksize
        self.verbose = verbose


class PCACore(AnalysisCore):
    def __init__(self, elements: List[str], max_bond: int=4, max_ring: int=8, chunksize: int=100,
                 exclude: Union[List[str], None]=None, descriptor_type: str='SOAP', nPCs: int=3,
                 n_parallel_jobs: int=1, verbose: bool=False):
        super().__init__(elements, max_bond, max_ring, chunksize, exclude, verbose)
        self.descriptor_type = descriptor_type
        self.desc = create_desc_gen(descriptor_type, elements)
        self.nPCs = nPCs
        self.n_jobs = n_parallel_jobs

        if self.n_jobs > 1 and self.verbose:
            print('Warning: printing descriptor construction progress when constructing descriptors in parallel has been known to cause crashes. Proceed with caution.')

        # Create bonding descriptor template.
        self.bonding_properties = []
        if 'natoms' in self.implemented_properties:
            for i in self.implemented_elements:
                self.bonding_properties.append(f'natoms_{i}')
                if 'aromaticity' in self.implemented_properties:
                    self.bonding_properties.append(f'n_aromatic_{i}')
        if 'nbonds_and_nrings' in self.implemented_properties:
            for index, i in enumerate(self.implemented_elements):
                for j in self.implemented_elements[index:]:
                    for k in self.implemented_bond_orders:
                        self.bonding_properties.append(f'nbonds_{i}{k}{j}')
            for i in self.implemented_bond_orders:
                self.bonding_properties.append(f'nbonds_{i}')
            for i in self.implemented_ring_counts:
                self.bonding_properties.append(f'nrings_{i}')
                if 'aromaticity' in self.implemented_properties:
                    self.bonding_properties.append(f'nrings_{i}_aromatic')
        # if 'aromaticity' in self.implemented_properties:
            # self.bonding_properties.append('aromaticity')
        self.n_bonding_features = len(self.bonding_properties)


    def construct_structural(self, db_iterator):
        '''Construct a SOAP/MBTR descriptor for each molecule in a database selection.
    
        Iterates through a generator to extract an ASE Atoms object from each
        database row, then generates a single flattened descriptor vector from
        each Atoms object.
        
        Descriptor vector creation can be parallelised by passing a value to 
        self.n_parallel_jobs.
        
        Args:
            db_iterator: `Generator` object returned by an ASE database's `.select()` method.
        '''
        # Create initial list of Atoms objects (may take up a significant chunk of memory).
        atoms_list = [row.toatoms() for row in db_iterator]
        n_molecules = len(atoms_list)
        print(f'Loaded in {n_molecules} Atoms objects.')
        
        print(f'Starting generation of {self.descriptor_type} descriptors...')
        structural_descs = self.desc.create(atoms_list, n_jobs=self.n_jobs)
        print(f'{self.descriptor_type} descriptors generated.')
        return structural_descs
    

    def construct_bonding(self, db_iterator, n=None):
        '''Constructs a bonding descriptor for each molecule in a database selection.

        Iterates through a generator to extract an ASE Atoms object from each
        database row, then generates a single flattened descriptor vector from
        each Atoms object.

        Args:
            db_iterator: `Generator` object returned by an ASE database's `.select()` method.
            n: Number of rows in db_iterator. If left as None, assumes this should be `self.chunksize`.
        '''
        nrows = self.chunksize if n is None else n
        bond_descs = np.zeros((nrows, self.n_bonding_features))
        row_counter = -1
        for row in db_iterator:
            row_counter += 1
            row_features = row.key_value_pairs.keys()
            for k, feature in enumerate(self.bonding_properties):
                if feature in row_features:
                    bond_descs[row_counter, k] = row[feature]
        return bond_descs

