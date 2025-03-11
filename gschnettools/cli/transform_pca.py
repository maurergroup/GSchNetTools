from gschnettools.pca import PCATransformer

class CLICommand:
    '''Use a set of fitted PCA models to obtain PCs for parsed databases.

    Given a list of parsed ASE databases, generates structural and bonding
    descriptors for all molecules and runs them through pretrained PCA models.
    Saves PCs for molecules across all databases into a single file, alongside
    an index map that specifies the database they came from.
    '''
    @staticmethod
    def add_arguments(parser):
        parser.add_argument('pca_models',
                            type=str,
                            help='Path to saved PCA models.')
        parser.add_argument('dbs',
                            nargs='+',
                            type=str,
                            help='Databases to transform.')
        parser.add_argument('-o',
                            '--outfile',
                            type=str,
                            default='./database_PCs.npz',
                            required=True,
                            help='Output file for principal components.')
        parser.add_argument('-c',
                            '--chunksize',
                            default=100,
                            type=int,
                            help='Chunk size to break the database up into, to avoid excessive memory usage.')
        parser.add_argument('-n',
                            '--num_cores',
                            type=int,
                            default=1,
                            help='Number of cores to use when constructing structural descriptors.')
        parser.add_argument('-e',
                            '--extra_properties',
                            nargs='*',
                            help='Database keys of additional properties to pass through to output file.')
        parser.add_argument('--verbose',
                            action='store_true',
                            help='Whether to use verbose printing during descriptor construction.')
        
    @staticmethod
    def run(args):
        transformer = PCATransformer(args.pca_models, args.extra_properties, args.num_cores, 
                                     args.chunksize, args.verbose)
        transformer.transform(args.dbs, args.outfile)