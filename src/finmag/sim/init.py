"""Set up finmag's console and logfile output, on first use of ``finmag.sim``."""
import logging
import argparse
from finmag.util import configuration, ansistrm
from finmag.util.logging_helpers import start_logging_to_file

_FINMAG_LOG_LEVELS = {
    "EXTREMEDEBUG": 5,
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL
}

# If no finmag configuration file exists, create a default one in ~/.finmagrc.
configuration.create_default_finmagrc_file()

# Read the settings from the configuration file first.
logfiles = configuration.get_config_option("logging", "logfiles", "").split()
finmag_level = _FINMAG_LOG_LEVELS[
    configuration.get_config_option("logging", "console_logging_level", "DEBUG")]
color_scheme = configuration.get_config_option(
    "logging", "color_scheme", "light_bg")

# Parse command line options.
parser = argparse.ArgumentParser(
    description='Parse the logging level and colour scheme.',
    add_help=False, allow_abbrev=False)  # leave other options to the script
parser.add_argument("--verbosity", default=None,
                    choices=(
                        "extremedebug", "debug", "info", "warning", "error", "critical"),
                    help="Set the finmag logging level.")
parser.add_argument("--colour", default=None,
                    choices=("dark_bg", "light_bg", "none"),
                    help="Set the logging colour scheme.")
# Parse only known args so py.test can parse the remaining ones.
args, _ = parser.parse_known_args()

# The parsed command line options can override the configuration file settings.
if args.verbosity:
    finmag_level = _FINMAG_LOG_LEVELS[args.verbosity.upper()]
if args.colour:
    color_scheme = args.colour

# Apply the settings.
logger = logging.getLogger(name='finmag')
if logger.level == logging.NOTSET:  # keep a level the user has already set
    logger.setLevel(logging.DEBUG)

ch = ansistrm.ColorizingStreamHandler()
ch.setLevel(finmag_level)

formatter = logging.Formatter(
    '[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
ch.setFormatter(formatter)

try:
    ch.level_map = ansistrm.level_maps[color_scheme]
except KeyError:
    raise ValueError("Unkown color scheme: '{}' (allowed values: {})".format(
        color_scheme, ansistrm.level_maps.keys()))

logger.addHandler(ch)

# Now add file handlers for all logfiles listed in the finmag
# configuration file.
for f in logfiles:
    # XXX TODO: There still seems to be a small bug here. If a logfile
    # exists whose size is greater than the specified limit then the
    # RotatingFileHandler appears to leave it untouched. Thus we
    # should explicitly test for any existing logfiles here which are
    # too large and to a manual rollover if this is the case!
    maxBytes = int(configuration.get_config_option("logging", "maxBytes", 51200))
    backupCount = int(configuration.get_config_option("logging", "backupCount", 1))
    start_logging_to_file(f, formatter=formatter, mode='a', level=finmag_level,
                          rotating=True, maxBytes=maxBytes, backupCount=backupCount)
