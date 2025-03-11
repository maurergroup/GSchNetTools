from gschnettools.sample import DatabaseSampler
import os

class CLICommand:
    '''Subsample ASE databases according to the molecular weight distribution of a training database.

    Learns the molecular weight distribution in `train_db` and samples
    one or more databases in `dbs_to_sample` according to this distribution.
    Saves sampled databases alongside their originals, with `outfile_suffix`
    appended to their filenames.
    '''
    @staticmethod
    def add_arguments(parser):
        parser.add_argument('train_db',
                            type=str,
                            help='Database to learn molecular weight distribution from.')
        parser.add_argument('dbs_to_sample',
                            nargs='+',
                            help='Database(s) to sample according to learned molecular weight distribution.')
        parser.add_argument('-o',
                            '--outfile_suffix',
                            type=str,
                            default='_sampled',
                            help='String to append to sampled database name when saving.')
        parser.add_argument('-w',
                            '--bin_width',
                            type=float,
                            default=10.0,
                            help='Width of histogram bins in learned molecular weight distribution.')
        parser.add_argument('-s',
                            '--min_sample_size',
                            type=int,
                            default=100,
                            help='Minimum size of sampled databases.')

    @staticmethod
    def run(args):
        sampler = DatabaseSampler(args.bin_width, args.min_sample_size)
        sampler.train(args.train_db)
        for sample_db in args.dbs_to_sample:
            sample = sampler.sample(sample_db)
            outfile = os.path.splitext(sample_db)[0]+args.outfile_suffix+'.db'
            sampler.export_sampled(sample_db, sample, outfile)