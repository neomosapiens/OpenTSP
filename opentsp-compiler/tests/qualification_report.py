"""Invalidate a prior campaign result before prerequisite checks or execution."""
import json
from pathlib import Path
import tempfile


def early_begin(*, enabled, output_flag, tier, suffix=None, required_flag=None, argv=None,
                parser_factory=None):
    """Invalidate an explicit report before importing optional dependencies.

    Use the caller's CLI grammar to locate the output; normal parsing owns validation.
    Imports and help requests perform no campaign and leave reports untouched.
    """
    if not enabled:
        return
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    import argparse
    if parser_factory is not None:
        parser = parser_factory()
        # The factory returns a fresh parser. Keep its complete option grammar,
        # including ambiguity and separator rules; normal execution owns value
        # validation. Explicit output paths must be invalidated even when an
        # unrelated value or prerequisite is invalid.
        help_text = parser.format_help()
        parser.format_help = lambda: help_text
        parser.exit_on_error = False
        for action in parser._actions:
            action.required, action.type, action.choices = False, None, None
        parser._mutually_exclusive_groups = []
        output_action = next(action for action in parser._actions if output_flag in action.option_strings)
        missing = object()
        output_action.default = missing
        try:
            parsed, _ = parser.parse_known_args(arguments)
        except argparse.ArgumentError:
            return
        except SystemExit as error:
            if error.code == 0:  # Actual CLI help exits before optional imports.
                raise
            return
        if required_flag:
            campaign = next(action for action in parser._actions if required_flag in action.option_strings)
            if not getattr(parsed, campaign.dest):
                return
        output = getattr(parsed, output_action.dest)
        if output is not missing:
            begin(Path(output)/suffix if suffix else Path(output), tier)
        return
    option_arguments = arguments[:arguments.index('--')] if '--' in arguments else arguments
    if ('--help' in option_arguments or '-h' in option_arguments or
            (required_flag and required_flag not in option_arguments)):
        return
    value_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    value_parser.add_argument(output_flag, dest='output')
    output = None
    for index, value in enumerate(arguments):
        if value == '--':
            break
        if value.startswith(output_flag+'='):
            output = value[len(output_flag)+1:]
        elif value == output_flag and index+1 < len(arguments):
            # Argparse accepts '-' and negative-number spellings as values.
            try:
                parsed, _ = value_parser.parse_known_args([output_flag, arguments[index+1]])
            except argparse.ArgumentError:
                continue
            output = parsed.output
    if output is not None:
        begin(Path(output)/suffix if suffix else Path(output), tier)


def begin(path, tier):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.qualification-',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({'passed': False, 'status': 'incomplete', 'tier': tier}, stream)
            stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
