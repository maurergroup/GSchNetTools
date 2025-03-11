from gschnettools.common import PCACore

import numpy as np
from ase.db import connect
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass

# Object type imports
from typing import Generator, Tuple, Union, Any, Optional, List
from numpy.typing import ArrayLike
from ase.db.core import Database


@dataclass
class PCASaveParams:
    elements: List[str]
    descriptor_type: str
    nPCs: int
    max_bond: int
    max_ring: int
    exclude: List[str]   


class PCAFitter(PCACore):
    '''Fit PCA models on parsed databases.

    Reads a set of ASE databases, constructs structural and bonding descriptors
    for every molecule and incrementally trains a PCA model for each. Input
    databases must have been previously parsed with `DatabaseParser`, as the
    bonding descriptor is formed from these properties.

    Optionally allows for proportionally sampling across all databases to
    pre-train a `StandardScaler` to normalise each descriptor, although this
    is usually not necessary (only centers PCs around zero).

    Outputs scikit-learn `IncrementalPCA` and `StandardScaler` objects in a
    Numpy .npz file, to be used by `PCATransformer`.

    Args:
        elements: List of all elements that could feature in a database during parsing.
        descriptor_type (optional, default='SOAP'): DScribe descriptor type to use as structural descriptor.
        n_PCA_components (optional, default=3): Number of PCs to output for each descriptor.
        normalise (optional, default=False): Whether to enable normalisation of features.
        norm_samples (optional, default=0): Number of samples to use in normalisation, 0 disables.
        n_parallel_jobs (optional, default=1): Number of cores to parallelise structural descriptor creation across.
        max_bond (optional, default=4): Maximum bond order to consider.
        max_ring (optional, default=8): Maximum ring size to consider.
        chunksize (optional, default=1000): Size of chunks to split database into, to avoid excessive memory usage.
        exclude (optional, default=None): List of implemented properties to avoid parsing.
        print_descriptor_progress (optional, default=False): Whether to print additional information as structural descriptors are generated.
    '''
    def __init__(self, elements: List[str], 
                 descriptor_type: str='SOAP', n_PCA_components: int=3, 
                 normalise: bool=False, norm_samples: int=0, n_parallel_jobs: int=1, 
                 max_bond: int=4, max_ring: int=8, chunksize: int=1000, 
                 exclude: Union[List[str], None]=None, print_descriptor_progress: bool=False):
        super().__init__(elements, max_bond, max_ring, chunksize, exclude, 
                         descriptor_type, n_PCA_components, n_parallel_jobs, 
                         print_descriptor_progress)
        if normalise:
            self.n_samples = norm_samples
        else: 
            self.n_samples = 0


    def sample_normalise_dbs(self, dbs: List[Database]):
        '''Proportionally sample features from each database to construct feature scalers.
        
        Args:
            dbs: List of ASE databases to sample from.
        '''
        db_lens = [len(db) for db in dbs]
        if self.n_samples > sum(db_lens):
            raise ValueError('More samples requested than there are molecules across all databases.')
        
        sample_percent = self.n_samples/sum(db_lens)
        sample_counts = [int(np.floor(sample_percent*l)) for l in db_lens]
        sample_ids = [np.random.choice([j+1 for j in range(db_lens[i])], size=sc, replace=False) for i, sc in enumerate(sample_counts)]

        sampled_struct_descs = np.zeros((self.n_samples, self.desc.get_number_of_features()))
        sampled_bond_descs = np.zeros((self.n_samples, self.n_bonding_features))
        start_idx = 0
        end_idx = sample_counts[0]
        for i in range(len(dbs)):
            sel = dbs[i].select(filter=lambda r: r.id in sample_ids[i])
            sampled_struct_descs[start_idx:end_idx, :] = self.construct_structural(sel)
            sel = dbs[i].select(filter=lambda r: r.id in sample_ids[i])
            sampled_bond_descs[start_idx:end_idx, :] = self.construct_bonding(sel)
            
            if i < len(dbs)-1:
                start_idx += sample_counts[i]
                end_idx += sample_counts[i+1]

        struct_desc_scaler = StandardScaler(with_std=False).fit(sampled_struct_descs)
        bond_desc_scaler = StandardScaler(with_std=False).fit(sampled_bond_descs)

        return struct_desc_scaler, bond_desc_scaler


    def fit(self, db_files: List[str], savefile: str):
        '''Construct and fit PCAs for the structural and bonding descriptors.

        Due to the size of the structural descriptor vectors, these get fed into an
        incremental PCA (iPCA) model as training data, database by database, in order
        to maintain memory efficiency. The bonding descriptor vectors are fed into a
        regular PCA as a single batch of training data. These two PCAs are used to
        reduce the dimensionality of the two vectors to a `self.n_PCA_components` length
        vector for each molecule.
        '''
        print('----------------------------------------------')
        print('Initialising...')
        n_dbs = len(db_files)
        dbs = [connect(db) for db in db_files]
        if self.n_samples > 0:
            selections = [db.select() for db in dbs]
            structure_scaler, bonding_scaler = self.sample_normalise_dbs(selections)
        else:
            structure_scaler = StandardScaler(with_std=False).fit(np.zeros((1, self.desc.get_number_of_features())))
            bonding_scaler = StandardScaler(with_std=False).fit(np.zeros((1, self.n_bonding_features)))
        print('Initialisation complete. Starting iterations over databases.')
        print('----------------------------------------------')
        print()

        # Set up iPCA for structural descriptors
        structure_PCA = IncrementalPCA(n_components=self.nPCs, whiten=True)
        bonding_PCA = IncrementalPCA(n_components=self.nPCs, whiten=True)

        for i in range(n_dbs):
            print('----------------------------------------------')
            n_molecules = len(dbs[i])
            print(f'Database: {db_files[i]} ({n_molecules} rows)')

            print(f'Database loaded, incrementally training PCAs in batches of {self.chunksize}.\n')
            if self.chunksize > n_molecules:
                raise ValueError('chunksize is greater than the number of rows in the database! Lower chunksize and try again.')
            num_rows_divisible = n_molecules - (n_molecules % self.chunksize)
            savepoints = [i for i in range(self.chunksize, num_rows_divisible + self.chunksize, self.chunksize)]
            if self.chunksize != n_molecules:
                savepoints.append(n_molecules)
            savepoints.insert(0, 0)

            for j in range(len(savepoints)-1):
                cache_start = savepoints[j]
                cache_end = savepoints[j+1]
                print(f'Chunk {j+1}: molecules {cache_start+1}-{cache_end}')

                iterator = dbs[i].select(f'id>{cache_start}, id<={cache_end}')
                print('Constructing structural descriptors...')
                struct_descs = self.construct_structural(iterator)

                iterator = dbs[i].select(f'id>{cache_start}, id<={cache_end}')
                print('Constructing bonding descriptors...')
                bond_descs = self.construct_bonding(iterator)

                print('Training iPCA for structural descriptors...')
                structure_PCA.partial_fit(structure_scaler.transform(struct_descs))
                print('Training iPCA for bonding descriptors...')
                bonding_PCA.partial_fit(bonding_scaler.transform(bond_descs))
                print('Done.\n')

            print('Iteration complete.')
            print('----------------------------------------------')
            print()

        print('----------------------------------------------')
        print('Database loops complete.')

        self.save_PCA_objects(savefile, bonding_PCA, structure_PCA, bonding_scaler, structure_scaler)
        print(f'Saved PCA objects to {savefile}.')

        print('Finished.')
        print('----------------------------------------------')

        return 0


    def save_PCA_objects(self, filename: str, 
                         b_pca: IncrementalPCA, s_pca: IncrementalPCA, 
                         b_scaler: StandardScaler, s_scaler: StandardScaler):
        '''Save final trained PCA objects as an uncompressed .npz archive.
        
        These can then be used to retrieve principal components of other
        databases, using the PCA fitting done here.
        
        Args:
            filename: Filename to save archive to.
            b_pca: Trained bonding PCA object.
            s_pca: Trained structural PCA object.
            b_scaler: Trained bonding feature normalisation scaler object.
            s_scaler: Trained structural feature normalisation scaler object.
            '''
        params = PCASaveParams(self.implemented_elements, self.descriptor_type, self.nPCs,
                               self.max_bond, self.max_ring, self.exclude)
        np.savez(filename, b_pca=b_pca, s_pca=s_pca, b_scaler=b_scaler, s_scaler=s_scaler,
                 params=params)


class PCATransformer(PCACore):
    '''Transform bonding and structural descriptors using previously fit PCA models.

    Loads PCA models and necessary parameters from `fit_file`, then
    can be applied to multiple databases at once to yield a single
    unified Numpy .npz file containing PCs of bonding and structural
    descriptors.

    If databases have extra properties that should be output alongside
    PCs, these can be obtained by specifying their key name in 
    `extra_properties`.

    Args: 
        fit_file: .npz file output by `PCAFitter`, containing PCA models.
        extra_properties (optional, default=None): List of key names from databases to include as additional arrays in output files.
        n_parallel_jobs (optional, default=1): Number of cores to parallelise structural descriptor creation across.
        chunksize (optional, default=1000): Size of chunks to split database into, to avoid excessive memory usage.
        print_descriptor_progress (optional, default=False): Whether to print additional information as structural descriptors are generated.
    '''
    def __init__(self, fit_file: str, extra_properties: Union[List[str], None]=None,
                 n_parallel_jobs: int=1, chunksize: int=1000,
                 print_descriptor_progress: bool = False):

        # Load in arguments as class attributes.
        self.fit_file = fit_file
        with np.load(fit_file, allow_pickle=True) as pca_fits:
            self.b_pca = pca_fits['b_pca'].item()
            self.s_pca = pca_fits['s_pca'].item()
            params = pca_fits['params'].item()
            super().__init__(params.elements, params.max_bond, params.max_ring, 
                             chunksize, params.exclude, params.descriptor_type, 
                             params.nPCs, n_parallel_jobs, 
                             print_descriptor_progress)
            self.b_scaler = pca_fits['b_scaler'].item()
            self.s_scaler = pca_fits['s_scaler'].item()
        if extra_properties is None:
            self.extra_properties = []
        else:
            self.extra_properties = extra_properties


    def transform(self, db_list: List[str], savefile: str):
        '''Performs PCA transformation.

        All databases passed in a single call are transformed together into
        a consolidated output file, so all generated iterations can be
        contained together. Output files with multiple databases include
        an `iter_map` key that specifies the iteration each molecule came
        from (assuming they were passed here in an ordered fashion).

        Args:
            db_list: List of ASE database files to transform molecules from.
            savefile: Path to save a .npz file containing PCs to.
        '''
        dbs = [connect(db) for db in db_list]
        n_dbs = len(dbs)
        db_counts = [db.count() for db in dbs]
        n_rows_tot = sum(db_counts)
        print(f'Need to transform PCs for {n_rows_tot} molecules.')

        # Set up global data arrays
        b_pcs = np.zeros((n_rows_tot, self.nPCs))
        s_pcs = np.zeros((n_rows_tot, self.nPCs))
        extras = {prop: np.zeros(n_rows_tot) for prop in self.extra_properties}
        iter_map = None

        for i in range(n_dbs):
            print('----------------------------------------------')
            print(f'Database {i+1}: {db_list[i]} ({db_counts[i]} rows)')

            start_idx = sum(db_counts[:i])
            end_idx = sum(db_counts[:i+1])

            if iter_map is None:
                iter_map = np.zeros(db_counts[i], dtype=int)
            else:
                iter_map = np.concatenate((iter_map, np.full(db_counts[i], i, dtype=int)))

            print('Constructing structural descriptors...')
            chunk_acc = 0
            chunk_idx = 1
            while chunk_acc < dbs[i].count():
                print(f'Chunk {chunk_idx}')
                chunk_start_idx = start_idx + chunk_acc
                if chunk_acc+self.chunksize > dbs[i].count():
                    n_rows_added = dbs[i].count()-chunk_acc
                else:
                    n_rows_added = self.chunksize
                chunk_end_idx = chunk_start_idx + n_rows_added

                iterator = dbs[i].select([
                    ('id', '>=', chunk_acc+1),
                    ('id', '<', chunk_acc+1 + n_rows_added)
                ])
                struct_descs = self.construct_structural(iterator)
                print('    Transforming chunk of structural descriptors...')
                print(f'    Adding {n_rows_added} rows - {chunk_start_idx}:{chunk_end_idx} (global) - {chunk_acc+1}:{chunk_acc+1+n_rows_added} (local)')
                s_pcs[chunk_start_idx:chunk_end_idx, :] = self.s_pca.transform(self.s_scaler.transform(struct_descs))
                chunk_acc += n_rows_added
                chunk_idx += 1

            iterator = dbs[i].select()
            print('Constructing bonding descriptors and collecting properties...')
            bond_descs = self.construct_bonding(iterator, n=db_counts[i])
            
            print('Transforming bonding descriptors...')
            b_pcs[start_idx:end_idx, :] = self.b_pca.transform(self.b_scaler.transform(bond_descs))

            if len(self.extra_properties) > 0:
                print('Assembling extra properties...')
                iterator = dbs[i].select()
                j = 0
                for row in iterator:
                    for prop in self.extra_properties:
                        extras[prop][start_idx+j] = row.key_value_pairs[prop]
                    j += 1


            print('Database complete.')
            print('----------------------------------------------\n')

        print('----------------------------------------------')
        print('Database loops complete.')

        b_ratios = self.b_pca.explained_variance_ratio_
        s_ratios = self.s_pca.explained_variance_ratio_
        np.savez(savefile, b_pcs=b_pcs, s_pcs=s_pcs,
                 b_ratios=b_ratios, s_ratios=s_ratios,
                 iter_map=iter_map, **extras)

