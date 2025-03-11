import argparse
from gschnettools import __version__
import textwrap
from importlib import import_module


commands = [
    ('parse', 'gschnettools.cli.parse'),
    ('fit_pca', 'gschnettools.cli.fit_pca'),
    ('transform_pca', 'gschnettools.cli.transform_pca'),
    ('sample', 'gschnettools.cli.sample')
]

class CLIError(Exception):
    """Error for CLI commands.

    A subcommand may raise this.  The message will be forwarded to
    the error() method of the argument parser."""


def main(prog='gstools', description='G-SchNet toolkit CLI.', version=__version__,
         commands=commands, args=None):
    
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument('--version', action='version', version=f'GSchNetTools {version}')

    subparsers = parser.add_subparsers(title='Subcommands',
                                       dest='command')
    helpparser = subparsers.add_parser('help',
                                       description='Help',
                                       help='Help for subcommand.')
    helpparser.add_argument('helpcommand',
                            nargs='?',
                            metavar='sub-command',
                            help='Provide help for subcommand.')

    functions, parsers = {}, {}
    for command, modname in commands:
        cmd = import_module(modname).CLICommand

        docstring = cmd.__doc__
        parts = docstring.split('\n', 1)
        if len(parts) == 1:
            doc_short = docstring
            doc_long = docstring
        else:
            doc_short, doc_body = parts
            doc_long = doc_short + '\n' + textwrap.dedent(doc_body)

        subparser = subparsers.add_parser(command,
                                          help=doc_short,
                                          description=doc_long)
        cmd.add_arguments(subparser)
        functions[command] = cmd.run
        parsers[command] = subparser

    args = parser.parse_args(args)

    if args.command == 'help':
        if args.helpcommand is None:
            parser.print_help()
        else:
            parsers[args.helpcommand].print_help()
    elif args.command is None:
        parser.print_usage()
    else:
        f = functions[args.command]
        try:
            if f.__code__.co_argcount == 1:
                f(args)
            else:
                f(args, parsers[args.command])
        except KeyboardInterrupt:
            pass
        except CLIError as x:
            parser.error(x)
        except Exception as x:
            # l1 = '{}: {}\n'.format(x.__class__.__name__, x)
            # parser.error(l1)
            raise
