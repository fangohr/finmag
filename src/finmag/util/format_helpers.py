"""Readable durations and sizes. Free of dolfin, unlike ``finmag.util.helpers``."""


def format_time(num_seconds):
    """
    Given a number of seconds, return a string with `num_seconds`
    converted into a more readable format (including minutes and
    hours if appropriate).

    """
    hours = int(num_seconds / 3600.0)
    r = num_seconds - 3600 * hours
    minutes = int(r / 60.0)
    seconds = r - 60 * minutes

    res = "{} h ".format(hours) if (hours > 0) else ""
    res += "{} min ".format(minutes) if (minutes >
                                         0 or (minutes == 0 and hours > 0)) else ""
    res += "{:.2f} seconds".format(seconds)
    return res


def make_human_readable(nbytes):
    """
    Given a number of bytes, return a string of the form "12.2 MB" or "3.44 GB"
    which makes the number more digestible by a human reader. Everything less
    than 500 MB will be displayed in units of MB, everything above in units of GB.
    """
    if nbytes < 500 * 1024 ** 2:
        res = '{:.2f} MB'.format(nbytes / 1024 ** 2)
    else:
        res = '{:.2f} GB'.format(nbytes / 1024 ** 3)
    return res
