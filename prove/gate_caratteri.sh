#!/usr/bin/env bash
# Gate caratteri di AGENTS.md sui file tracciati: whitelist, EXIT 1 se passa
# un alfabeto non previsto. Uso: bash prove/gate_caratteri.sh
set -u
cd "$(dirname "$0")/.."
git ls-files -z | xargs -0 perl -CSD -e '
  my $h = 0;
  for my $f (@ARGV) {
    next if -B $f;
    open my $F, "<", $f or die "$f: $!";
    my $n = 0;
    while (<$F>) {
      $n++;
      while (/([^\x00-\x7F])/g) {
        my $c = $1;
        unless ($c =~ /^[\x{00A0}-\x{024F}\x{0370}-\x{03FF}\x{2010}-\x{2027}\x{2190}-\x{21FF}\x{2200}-\x{22FF}\x{20AC}]$/) {
          printf "%s:%d: U+%04X\n", $f, $n, ord($c);
          $h++;
        }
      }
    }
  }
  print $h ? "FALLITO $h\n" : "PULITO\n";
  exit($h ? 1 : 0);'
