from gschnettools.pca import PCAFitter

class CLICommand:
    '''Fit a pair of PCA models to the bonding and structural descriptors of molecules in databases.

    Concatenates molecules in parsed ASE databases to incrementally train
    PCA models for high-dimensional structural and bonding descriptors.

    Saves models and parameters needed for transforming these and other
    databases.
    '''

    @staticmethod
    def add_arguments(parser):
        parser.add_argument('dbs',
                            nargs='+',
                            type=str,
                            help='Databases to train from.')
        parser.add_argument('-o',
                            '--outfile',
                            type=str,
                            default='./pca_out.npz',
                            required=True,
                            help='Output file for PCA models.')
        parser.add_argument('-e',
                            '--elements',
                            nargs='*',
                            default=['H', 'Li', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Te', 'Br', 'I'],
                            help='List of all the elements that will be encountered in the database.')
        parser.add_argument('-c',
                            '--chunksize',
                            default=100,
                            type=int,
                            help='Chunk size to break the database up into, to avoid excessive memory usage.')
        parser.add_argument('-r',
                            '--max_ring',
                            default=8,
                            type=int,
                            help='Maximum ring size to consider.')
        parser.add_argument('-b',
                            '--max_bond',
                            default=4,
                            type=int,
                            help='Maximum bond order to consider.')
        parser.add_argument('-d',
                            '--descriptor',
                            type=str,
                            choices=['SOAP', 'MBTR'],
                            default='SOAP',
                            help='Structural descriptor type.')
        parser.add_argument('-n',
                            '--num_cores',
                            type=int,
                            default=1,
                            help='Number of cores to use when constructing structural descriptors.')
        parser.add_argument('-p',
                            '--components',
                            type=int,
                            default=3,
                            help='Number of principal components to output for each descriptor type.')
        parser.add_argument('--exclude_properties',
                            nargs='*',
                            help='Implemented properties that should not be used within bonding descriptors.')
        parser.add_argument('-s',
                            '--n_samples',
                            type=int,
                            default=0,
                            help='Number of samples to take across databases for feature scaling (0 disables scaling).')
        parser.add_argument('--verbose',
                            action='store_true',
                            help='Whether to use verbose printing during descriptor construction.')
        

    @staticmethod
    def run(args):
        do_norm = True if args.n_samples > 0 else False
        fitter = PCAFitter(args.elements, args.descriptor, args.components,
                           do_norm, args.n_samples, args.num_cores, args.max_bond,
                           args.max_ring, args.chunksize, args.exclude_properties,
                           args.verbose)
        fitter.fit(args.dbs, args.outfile)