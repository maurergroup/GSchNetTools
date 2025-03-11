from gschnettools.dbanalysis import DatabaseParser

class CLICommand:
    """Extract bonding features from molecules in a database.

    Iterates through every molecule in a provided ASE database,
    computes bonding features and saves to a new database with
    each feature as a potential column.

    If new features have been added, e.g. by an update to this
    package, these features can be added to existing parsed
    databases without starting from scratch using the '--mode'
    argument.
    """

    @staticmethod
    def add_arguments(parser):
        parser.add_argument('db',
                            help='Path to the database to be parsed/updated.')
        parser.add_argument('-e',
                            '--elements',
                            nargs='*',
                            default=['H', 'Li', 'B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Te', 'Br', 'I'],
                            help='List of all the elements that will be encountered in the database.')
        parser.add_argument('-m',
                            '--mode',
                            choices=['parse', 'update'],
                            default='parse',
                            help=('Which mode to run dbAutoAnalysis in. Running in parse mode will take an'
                                  'unparsed database and fully parse it to attach the currently implemented'
                                  'properties. Running in update mode will search each database entry for missing'
                                  'properties, calculating them and updating database rows if needs be.'))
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
        parser.add_argument('--exclude_properties',
                            nargs='*',
                            help='Implemented properties that should not be calculated.')
        parser.add_argument('--verbose',
                            action='store_true',
                            help='Whether to output all parsing steps or stay quiet.')
        
    @staticmethod
    def run(args):
        dbparser = DatabaseParser(args.elements, args.max_bond, args.max_ring, 
                                  args.chunksize, args.exclude_properties, args.verbose)
        dbparser(args.db, args.mode)
