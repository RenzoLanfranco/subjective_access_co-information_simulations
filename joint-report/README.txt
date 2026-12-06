Joint report simulation reproduction files

The original symmetric appeal simulation is bundled as run_subjective_access_coinfo.m.
It uses base MATLAB and requires no input data files or add-on toolboxes.

1. Extract the archive and set MATLAB's Current Folder to the extracted folder.
2. In a fresh MATLAB session run:

   run_subjective_access_coinfo

   From a terminal where MATLAB is on PATH, the equivalent is:

   matlab -batch "run_subjective_access_coinfo"

3. The script writes into simulation_symmetric/ under the current folder.
   Each rerun replaces matching filenames in that output folder. The archived
   comparison tables live in reference_outputs/ and remain separate.

Expected numeric outputs
  population_summary_symmetric.csv
  finite_sample_summary_symmetric.csv
  order_recovery_symmetric.csv
  population_robustness_symmetric.csv
  population_robustness_summary_symmetric.csv

The script also generates a MATLAB results file and PDF and PNG figures.
The comparison below concerns the numeric CSV outputs.

Compare the archived and generated values in MATLAB:

   files = dir(fullfile('reference_outputs', '*.csv'));
   assert(numel(files) == 5);
   for k = 1:numel(files)
       name = files(k).name;
       expected = readtable(fullfile('reference_outputs', name));
       generated = readtable(fullfile('simulation_symmetric', name));
       assert(isequaln(expected, generated), 'Mismatch in %s', name);
       fprintf('Matched %s\n', name);
   end

Verification on 4 December 2026
Environment: MATLAB R2024b Update 10 (24.2.0.3361896) on macOS Apple silicon
An isolated run reproduced all five numeric CSV outputs byte for byte.
The original MATLAB release was not recorded in the archive.
SHA256SUMS.txt identifies the packaged script and reference tables.
On macOS, run shasum -a 256 -c SHA256SUMS.txt in the extracted folder.
