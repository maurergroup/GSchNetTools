from ase.db import connect
import matplotlib.pyplot as plt
import numpy as np
import random
import os

from ase.db.core import Database


class DatabaseSampler:
    '''Subsample one or more ASE databases based on the molecular weight distribution of a training database.

    Args:
        bin_width (optional, default=10): Width of histogram bins in learned molecular weight distribution.
        min_sample_size (optional, default=100): Minimum size of sampled databases.
    '''
    def __init__(self, sample_type='molwt', bin_width=10, min_sample_size=100):
        if sample_type in ['molwt', 'natoms']:
            self.sample_type = sample_type
            self.property_func = {'molwt': self.get_masses, 'natoms': self.get_natoms}[sample_type]
        else:
            raise ValueError('Unknown sample type, must be one of ["molwt", "natoms"].')
        self.bin_width = bin_width
        self.min_sample_size = min_sample_size
        self.train_densities, self.bins = None, None
        

    def get_masses(self, db: Database):
        masses = np.zeros(len(db))
        for i in range(len(db)):
            row = db.get(i+1)
            masses[i] = row.mass
        return masses
    
    def get_natoms(self, db: Database):
        natoms = np.zeros(len(db), dtype=int)
        for i in range(len(db)):
            row = db.get(i+1)
            natoms[i] = row.natoms
        return natoms


    def train(self, db_file: str):
        db = connect(db_file)
        prop = self.property_func(db)
        n_bins = np.ceil(max(prop)/self.bin_width)
        bins = self.bin_width * np.arange(n_bins+1) - 0.5
        heights, _, _ = plt.hist(prop, bins, density=True)
        train_densities = heights * self.bin_width
        plt.close()

        self.train_densities, self.bins = train_densities, bins
        return


    def sample(self, db_file: str):
        if self.train_densities is None or self.bins is None:
            raise RuntimeError('DatabaseSampler has not been trained!')
        
        db = connect(db_file)
        prop = self.property_func(db)
        bin_idxs = np.digitize(prop, self.bins) - 1
        grouped_data = {i: [] for i in range(len(self.train_densities))}
        data_idxs = [i for i in range(len(prop))]
        for data_idx, bin_idx in zip(data_idxs, bin_idxs):
            try:
                grouped_data[bin_idx].append(data_idx)
            except KeyError:
                continue

        gen_densities = {i: len(group)/len(prop) for i, group in grouped_data.items()}
        gen_sample = []
        previous = []
        while len(gen_sample) < self.min_sample_size:
            max_dec = {'idx': None, 'decrease': 0, 'density': 0}
            for i, density in enumerate(self.train_densities):
                try:
                    if density == 0.0: continue
                    percent_dec = (density - gen_densities[i]) / density
                    if percent_dec > max_dec['decrease'] and percent_dec != 1 and i not in previous:
                        max_dec['idx'] = i
                        max_dec['decrease'] = percent_dec
                        max_dec['density'] = density
                except ZeroDivisionError:
                    continue

            n_mols_in_bin = len(grouped_data[max_dec['idx']])
            for i, density in enumerate(self.train_densities):
                sample_len = int(density / max_dec['density'] * n_mols_in_bin)
                try:
                    grouped_data[i] = random.sample(grouped_data[i], sample_len)
                except ValueError:
                    continue

            gen_sample = [data_idx for data_list in grouped_data.values() for data_idx in data_list]
            previous.append(max_dec['idx'])

        return gen_sample


    def export_sampled(self, db_file, sample, outfile):
        db = connect(db_file)
        out_db = connect(outfile)
        out_db.metadata = db.metadata

        with out_db:
            for i in sample:
                row = db.get(i+1)
                atoms = row.toatoms(add_additional_information=True)
                kvp = row.key_value_pairs
                data = row.data
                out_db.write(atoms, key_value_pairs=kvp, data=data)

        return
