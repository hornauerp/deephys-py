# Example metadata

Metadata tables describe your recordings: which condition, treatment, dose or cell type each
one has, and how deephys should group and cut them. Pass one with `--metadata` to
`deephys plan`, `deephys run` or `deephys import`. These examples show the common designs;
copy the one closest to yours and replace the identifiers.

| File | Design |
|---|---|
| [`metadata_run.csv`](metadata_run.csv) | raw recordings (`deephys run`): rows by chip, chip + well and file; windows, ordering and a separately grouped layout |
| [`metadata_import.csv`](metadata_import.csv) | existing sortings (`deephys import`): rows by sorter folder, explicit segments, a row for one segment folder |
| [`metadata_drug_response.csv`](metadata_drug_response.csv) | cell types from a drug response (tutorial 4, `source="response"`): a dose series per culture, treated and control cultures |
| [`metadata_cell_type_labels.csv`](metadata_cell_type_labels.csv) | cell types from known cultures (tutorial 4, `source="metadata"`): pure E, pure I and mixed cultures |

CSV and YAML (a list of mappings with the same keys) both work.

## How a row finds its recording

A row identifies its recording by one of:

- **`file`**: a name, relative path or glob matched against the end of the raw file's path
  (for imports: the sorter folder's path), e.g. `*/000012/data.raw.h5`;
- **`chip_id`**, optionally with **`well`** (`well000`, `0` and `000` are the same stream).

When several rows match, fields merge from the least to the most specific row: `chip_id`,
then `chip_id` + `well`, then `file`. In `metadata_run.csv` the first row gives every well of
chip 10001 its plating date and the condition `WT`, the second makes `well001` `KO`, and the
`file` rows add treatment, segment label and windows to single recordings of that well. Two
rows of the same specificity that give a field different values are an error; a row that
matches no recording is reported by `deephys plan`.

## Columns

| Column | Meaning |
|---|---|
| `file`, `chip_id`, `well` | which recording(s) the row describes (see above) |
| `plating_date` | `YYYY-MM-DD`, `YYYYMMDD` or `YYMMDD`; gives `div` (days in vitro) at each recording |
| `condition`, `treatment`, `segment_label` | free text, stored with the recording |
| `sort_window` | part of the file to sort, in seconds: `60-660`, `60-` or `-600` |
| `analysis_windows` | windows within the segment for features, in seconds: `0-300;300-600` |
| `experiment` | groups recordings differently than by session, chip and well (e.g. keep a sparse electrode layout apart from a dense one of the same day) |
| `order` | order of the files of one well (default: recording start time) |
| `segments` | imports only: explicit segments of the sorting, in seconds: `0-600;600-1200` |
| `track_group` | unit tracking: wells with the same value form one track group (default: same chip and well) |
| any other column | kept as text and available in `Experiment` tables and `assemble_inputs` (e.g. `dose`, `group`, `cell_type`, `div` for imports without dates) |

## Cultures

Cross-validation and the cell-type step treat all recordings of one **culture** together.
A culture is identified by metadata columns (`identity_keys`), by default chip and plating
date. On multi-well plates (MaxTwo) the chip ID is the plate, so add the stream:
`identity_keys=("chip_id", "stream_id", "plating_date")`.
