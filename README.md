# Lab 3 KNN Classifier

This lab implements a 2D K-nearest neighbors classifier in MIPS assembly for a ICS 51 lab at UCI.

The program works with two kinds of points:

- Training points, where each line is `x y label`
- Query points, where each line is `x y`

For every query point, the program:

1. Computes its squared Euclidean distance to every training point.
2. Packs each `(distance, label)` pair into one 32-bit word.
3. Sorts those packed values with merge sort.
4. Looks at the first `K` neighbors.
5. Chooses the majority label and writes that prediction to the output file.

Each output line contains a single predicted label, either `0` or `1`.

## What `lab3.asm` Does

The file is organized around five functions:

- `euclidean_distance`
  Computes the squared Euclidean distance between two packed points.

- `read_gt_points_from_file`
  Reads the training file into `gt_points` and `gt_labels`.

- `build_distance_array`
  Builds `distance_buffer`, where each entry stores `(distance << 1) | label`.

- `merge_sort`
  Recursively sorts `distance_buffer` in ascending order.

- `majority_label_in_top_k`
  Counts labels among the first `K` sorted entries and returns the majority.
  Ties return `1`.

- `knn_classifier`
  Runs the full pipeline: read training data, read query data, classify each query, and write predictions.

## Data Representation

Points are packed into one 32-bit word:

- Upper 16 bits: `x`
- Lower 16 bits: `y`

Distance entries are also packed into one 32-bit word:

- Bits `31..1`: squared distance
- Bit `0`: label

That layout lets the code compare whole words during sorting, since smaller distances also produce smaller packed values.

## Input and Output Format

Training file:

```text
x y label
x y label
...
```

Query file:

```text
x y
x y
...
```

Output file:

```text
label
label
...
```

## Buffers and Limits

The implementation uses fixed-size global buffers:

- `data_buffer`: reads up to 300 bytes from an input file
- `gt_points`: up to 50 training points
- `gt_labels`: up to 50 training labels
- `distance_buffer`: up to 50 packed `(distance, label)` entries
- `predicted_labels`: up to 50 predictions

## How To Assemble

This repository does not include a `main` label, so `lab3.asm` is meant to be called by a driver or course test harness.

To assemble the file with MARS:

```bash
java -Djava.awt.headless=true -jar ../Mars4_5.jar nc a lab3.asm
```

If you want to run it yourself, create a small driver that loads file-name strings into:

- `$a0` = training file name
- `$a1` = query file name
- `$a2` = output file name
- `$a3` = `K`

Then call:

```asm
jal knn_classifier
```

## Notes and Limitations

- The parsers assume tightly formatted input. They expect one space between values and newline-separated rows.
- Training labels are parsed as a single ASCII digit, so labels other than `0` or `1` are not supported.
- The program reads only the first 300 bytes of each input file.
- There is no explicit error handling for failed file opens or reads.
- Very large coordinate differences can overflow the packed distance representation.