# load_env.sh -- sourced (not run) by align_sample.sh, check_setup.sh and bed_to_vcf.sh.
#
# Reads the resource paths from the file GRITS_ENV points at, or from the grits.env beside this file, then settles
# the phg-ropewalk variable. This is done here, after the config file, so that it also works for a user's own copy
# of an older grits.env that only knows the previous name. First one that is set wins:
#   GRITS_PHG_ROPEWALK, GRITS_ROPEBWT3 (deprecated name), PHG_ROPEWALK (PHG-Ropewalk's own variable)
source "${GRITS_ENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/grits.env}"
export GRITS_PHG_ROPEWALK="${GRITS_PHG_ROPEWALK:-${GRITS_ROPEBWT3:-${PHG_ROPEWALK:-}}}"
