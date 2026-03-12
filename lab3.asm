# ICS 51 Lab 3
# Implements a 2D K-nearest neighbors classifier in MIPS.
#
# Training file format:
#   x y label
#
# Query file format:
#   x y
#
# Output file format:
#   predicted_label

.data

# Shared text buffer used for file reads and output writes.
# The code reads up to 300 bytes and leaves extra room for a null terminator.
data_buffer:
    .space 304

# Packed training points: high 16 bits = x, low 16 bits = y.
gt_points:
    .space 200

# One 32-bit word per training label.
gt_labels:
    .space 200

# Packed values of the form (distance << 1) | label.
distance_buffer:
    .space 200

# Scratch space used while merging sorted subarrays.
temp_buffer:
    .space 200

# Predicted labels for query points before they are written out.
predicted_labels:
    .space 200

.text

# Returns the squared Euclidean distance between two packed points.
euclidean_distance:
    li   $t9, 0x0000FFFF     # mask for the low 16 bits
    sra  $t0, $a0, 16        # x1
    sra  $t2, $a1, 16        # x2

    and  $t1, $a0, $t9       # y1
    sll  $t1, $t1, 16
    sra  $t1, $t1, 16

    and  $t3, $a1, $t9       # y2
    sll  $t3, $t3, 16
    sra  $t3, $t3, 16

    sub  $t4, $t0, $t2       # dx
    sub  $t5, $t1, $t3       # dy

    mult $t4, $t4
    mflo $t4                 # dx^2

    mult $t5, $t5
    mflo $t5                 # dy^2

    add  $v0, $t4, $t5
    jr   $ra


# Reads labeled training points from a text file.
# Stores packed points into the array at $a1 and labels into the array at $a2.
# Returns the number of points loaded in $v0.
#
# Assumes each line is exactly: x y label\n
read_gt_points_from_file:
    move $t0, $a1            # points array base
    move $t1, $a2            # labels array base

    li   $v0, 13             # open
    li   $a1, 0              # read-only
    li   $a2, 0
    syscall
    move $t2, $v0            # file descriptor

    li   $v0, 14             # read
    move $a0, $t2
    la   $a1, data_buffer
    li   $a2, 300
    syscall
    move $t3, $v0            # bytes read

    la   $t4, data_buffer
    add  $t4, $t4, $t3
    sb   $zero, 0($t4)       # terminate the buffer for parsing

    li   $v0, 16             # close
    move $a0, $t2
    syscall

    la   $t2, data_buffer    # current input cursor
    lb   $t3, 0($t2)
    li   $t7, 10
    li   $t9, 0              # byte offset into the output arrays

readLine:
    li   $t5, 0              # x accumulator
    li   $t8, 0              # negative flag

StartXWhile:
    beq  $t3, 0x20, EndXWhile
    beq  $t3, 0x2D, SetNegFlagX
    addi $t4, $t3, -48
    mult $t5, $t7
    mflo $t5
    add  $t5, $t5, $t4
    j    ReadNewByteX

SetNegFlagX:
    li   $t8, 1

ReadNewByteX:
    addi $t2, $t2, 1
    lb   $t3, 0($t2)
    j    StartXWhile

EndXWhile:
    beq  $t8, $zero, ContinueToY
    sub  $t5, $zero, $t5

ContinueToY:
    addi $t2, $t2, 1
    lb   $t3, 0($t2)
    li   $t6, 0              # y accumulator
    li   $t8, 0              # negative flag

StartYWhile:
    beq  $t3, 0x20, EndYWhile
    beq  $t3, 0x2D, SetNegFlagY
    addi $t4, $t3, -48
    mult $t6, $t7
    mflo $t6
    add  $t6, $t6, $t4
    j    ReadNewByteY

SetNegFlagY:
    li   $t8, 1

ReadNewByteY:
    addi $t2, $t2, 1
    lb   $t3, 0($t2)
    j    StartYWhile

EndYWhile:
    beq  $t8, $zero, ContinueToPack
    sub  $t6, $zero, $t6

ContinueToPack:
    # Pack the point as [x:16][y:16].
    sll  $t5, $t5, 16
    andi $t6, $t6, 0x0000FFFF
    or   $t5, $t5, $t6

    addi $t2, $t2, 1
    lb   $t3, 0($t2)
    addi $t3, $t3, -48       # label is assumed to be one ASCII digit

    add  $t6, $t0, $t9
    sw   $t5, 0($t6)
    add  $t6, $t1, $t9
    sw   $t3, 0($t6)
    addi $t9, $t9, 4

    addi $t2, $t2, 2         # skip label and trailing newline
    lb   $t3, 0($t2)

    beq  $t3, $zero, return
    bge  $t9, 200, return    # stop at 50 points
    j    readLine

return:
    srl  $t9, $t9, 2
    move $v0, $t9
    jr   $ra


# Builds distance_buffer for one query point.
# Each entry stores the training distance in the upper 31 bits and
# the corresponding label in bit 0.
build_distance_array:
    addi $sp, $sp, -24
    sw   $s4, 0($sp)
    sw   $s3, 4($sp)
    sw   $s2, 8($sp)
    sw   $s1, 12($sp)
    sw   $s0, 16($sp)
    sw   $ra, 20($sp)

    move $s0, $a0            # query point
    move $s1, $a1            # training points
    move $s2, $a2            # training labels
    li   $s3, 0              # index

buildLoop:
    beq  $a3, $s3, returnDistArray
    sll  $t0, $s3, 2
    add  $t0, $s1, $t0
    lw   $a1, 0($t0)
    move $a0, $s0
    jal  euclidean_distance

    sll  $v0, $v0, 1

    sll  $t0, $s3, 2
    add  $t0, $s2, $t0
    lw   $a1, 0($t0)

    add  $t1, $a1, $v0
    la   $t2, distance_buffer
    sll  $t0, $s3, 2
    add  $t3, $t2, $t0
    sw   $t1, 0($t3)

    addi $s3, $s3, 1
    j    buildLoop

returnDistArray:
    lw   $ra, 20($sp)
    lw   $s0, 16($sp)
    lw   $s1, 12($sp)
    lw   $s2, 8($sp)
    lw   $s3, 4($sp)
    lw   $s4, 0($sp)
    addi $sp, $sp, 24
    jr   $ra


# Recursively sorts packed (distance, label) words in ascending order.
merge_sort:
    li   $t1, 1
    bgt  $a1, $t1, recurse
    j    mergeDone

recurse:
    addi $sp, $sp, -36
    sw   $s5, 0($sp)
    sw   $s4, 4($sp)
    sw   $s3, 8($sp)
    sw   $s2, 12($sp)
    sw   $s1, 16($sp)
    sw   $s0, 20($sp)
    sw   $a1, 24($sp)
    sw   $a0, 28($sp)
    sw   $ra, 32($sp)

    srl  $s0, $a1, 1        # mid = n / 2

    move $a1, $s0
    jal  merge_sort         # sort left half

    lw   $a0, 28($sp)
    lw   $a1, 24($sp)

    sll  $t0, $s0, 2
    add  $a0, $a0, $t0
    sub  $a1, $a1, $s0
    jal  merge_sort         # sort right half

    lw   $a0, 28($sp)
    lw   $a1, 24($sp)

    li   $s1, 0             # i
    move $s2, $s0           # j
    li   $s3, 0             # k
    la   $s4, temp_buffer

moveToAuxLoop:
    bge  $s1, $s0, endMoveToAuxLoop
    bge  $s2, $a1, endMoveToAuxLoop

    sll  $t1, $s1, 2
    sll  $t2, $s2, 2
    add  $t1, $t1, $a0
    add  $t2, $t2, $a0
    lw   $t1, 0($t1)
    lw   $t2, 0($t2)

    sltu $t3, $t2, $t1
    bne  $t3, $zero, fromRight

    sll  $t4, $s3, 2
    add  $t4, $t4, $s4
    sw   $t1, 0($t4)
    addi $s1, $s1, 1
    addi $s3, $s3, 1
    j    moveToAuxLoop

fromRight:
    sll  $t4, $s3, 2
    add  $t4, $t4, $s4
    sw   $t2, 0($t4)
    addi $s2, $s2, 1
    addi $s3, $s3, 1
    j    moveToAuxLoop

endMoveToAuxLoop:

leftArrRemainsLoop:
    bge  $s1, $s0, endLeftArrRemainsLoop

    sll  $t1, $s1, 2
    add  $t1, $t1, $a0
    lw   $s5, 0($t1)

    sll  $t1, $s3, 2
    add  $t1, $t1, $s4
    sw   $s5, 0($t1)

    addi $s1, $s1, 1
    addi $s3, $s3, 1
    j    leftArrRemainsLoop

endLeftArrRemainsLoop:

rightArrRemainsLoop:
    bge  $s2, $a1, endRightArrRemainsLoop

    sll  $t1, $s2, 2
    add  $t1, $t1, $a0
    lw   $s5, 0($t1)

    sll  $t1, $s3, 2
    add  $t1, $t1, $s4
    sw   $s5, 0($t1)

    addi $s2, $s2, 1
    addi $s3, $s3, 1
    j    rightArrRemainsLoop

endRightArrRemainsLoop:

    li   $t0, 0
copyBackToArrLoop:
    bge  $t0, $a1, endCopyBackToArrLoop

    sll  $t1, $t0, 2
    add  $t2, $t1, $s4
    lw   $s5, 0($t2)

    add  $t2, $t1, $a0
    sw   $s5, 0($t2)

    addi $t0, $t0, 1
    j    copyBackToArrLoop

endCopyBackToArrLoop:
    lw   $ra, 32($sp)
    lw   $a0, 28($sp)
    lw   $a1, 24($sp)
    lw   $s0, 20($sp)
    lw   $s1, 16($sp)
    lw   $s2, 12($sp)
    lw   $s3, 8($sp)
    lw   $s4, 4($sp)
    lw   $s5, 0($sp)
    addi $sp, $sp, 36

mergeDone:
    jr   $ra


# Returns the majority label among the first K sorted neighbors.
# Ties go to label 1.
majority_label_in_top_k:
    move $t0, $a2
    ble  $a2, $a1, use_k
    move $t0, $a1

use_k:
    li   $t1, 0             # i
    li   $t2, 0             # count_1

countLoop:
    bge  $t1, $t0, endCountLoop

    sll  $t3, $t1, 2
    add  $t3, $t3, $a0
    lw   $t4, 0($t3)

    andi $t4, $t4, 1
    add  $t2, $t2, $t4

    addi $t1, $t1, 1
    j    countLoop

endCountLoop:
    sub  $t3, $t0, $t2      # count_0

    bgt  $t2, $t3, return1
    blt  $t2, $t3, return0

    li   $v0, 1
    j    majorityDone

return1:
    li   $v0, 1
    j    majorityDone

return0:
    li   $v0, 0

majorityDone:
    jr   $ra


# End-to-end KNN classifier:
#   1. Load labeled training points.
#   2. Parse each query point.
#   3. Build, sort, and vote on its nearest neighbors.
#   4. Write one predicted label per line to the output file.
#
# Assumes the input files are tightly formatted and fit in data_buffer.
knn_classifier:
    addi $sp, $sp, -32
    sw   $ra, 28($sp)
    sw   $s7, 24($sp)
    sw   $s6, 20($sp)
    sw   $a3, 16($sp)       # K
    sw   $a2, 12($sp)       # output file name
    sw   $a1, 8($sp)        # query file name

    la   $a1, gt_points
    la   $a2, gt_labels
    jal  read_gt_points_from_file
    sw   $v0, 4($sp)        # N_gt

    li   $v0, 13            # open query file
    lw   $a0, 8($sp)
    li   $a1, 0
    li   $a2, 0
    syscall
    move $t0, $v0

    li   $v0, 14            # read query file
    move $a0, $t0
    la   $a1, data_buffer
    li   $a2, 300
    syscall
    move $t1, $v0

    la   $t2, data_buffer
    add  $t2, $t2, $t1
    sb   $zero, 0($t2)

    li   $v0, 16            # close query file
    move $a0, $t0
    syscall

    la   $s7, data_buffer   # current read position
    li   $s6, 0             # number of query points processed
    lb   $t3, 0($s7)

ClassifierReadLine:
    beq  $t3, $zero, endReadQueries
    bge  $s6, 50, endReadQueries

    li   $t7, 10
    li   $t5, 0             # x accumulator
    li   $t8, 0             # negative flag

StartQueryXWhile:
    beq  $t3, 0x20, EndQueryXWhile
    beq  $t3, 0x2D, SetNegFlagQueryX
    addi $t4, $t3, -48
    mult $t5, $t7
    mflo $t5
    add  $t5, $t5, $t4
    j    ReadNewByteQueryX

SetNegFlagQueryX:
    li   $t8, 1

ReadNewByteQueryX:
    addi $s7, $s7, 1
    lb   $t3, 0($s7)
    j    StartQueryXWhile

EndQueryXWhile:
    beq  $t8, $zero, ContinueToQueryY
    sub  $t5, $zero, $t5

ContinueToQueryY:
    addi $s7, $s7, 1
    lb   $t3, 0($s7)
    li   $t6, 0             # y accumulator
    li   $t8, 0             # negative flag

StartQueryYWhile:
    beq  $t3, $t7, EndQueryYWhile
    beq  $t3, $zero, EndQueryYWhile
    beq  $t3, 0x2D, SetNegFlagQueryY
    addi $t4, $t3, -48
    mult $t6, $t7
    mflo $t6
    add  $t6, $t6, $t4
    j    ReadNewByteQueryY

SetNegFlagQueryY:
    li   $t8, 1

ReadNewByteQueryY:
    addi $s7, $s7, 1
    lb   $t3, 0($s7)
    j    StartQueryYWhile

EndQueryYWhile:
    beq  $t8, $zero, ContinueToClassify
    sub  $t6, $zero, $t6

ContinueToClassify:
    # Pack the query point as [x:16][y:16].
    sll  $t5, $t5, 16
    andi $t6, $t6, 0xFFFF
    or   $t5, $t5, $t6

    move $a0, $t5
    la   $a1, gt_points
    la   $a2, gt_labels
    lw   $a3, 4($sp)
    jal  build_distance_array

    la   $a0, distance_buffer
    lw   $a1, 4($sp)
    jal  merge_sort

    la   $a0, distance_buffer
    lw   $a1, 4($sp)
    lw   $a2, 16($sp)
    jal  majority_label_in_top_k

    la   $t0, predicted_labels
    sll  $t1, $s6, 2
    add  $t0, $t0, $t1
    sw   $v0, 0($t0)

    addi $s6, $s6, 1

    lb   $t3, 0($s7)
    beq  $t3, $zero, endReadQueries
    addi $s7, $s7, 1
    lb   $t3, 0($s7)
    j    ClassifierReadLine

endReadQueries:
    la   $t0, data_buffer
    li   $t1, 0

buildOutputLoop:
    bge  $t1, $s6, endBuildOutputLoop

    la   $t2, predicted_labels
    sll  $t3, $t1, 2
    add  $t2, $t2, $t3
    lw   $t4, 0($t2)

    addi $t4, $t4, 48
    sb   $t4, 0($t0)
    addi $t0, $t0, 1

    li   $t5, 10
    sb   $t5, 0($t0)
    addi $t0, $t0, 1

    addi $t1, $t1, 1
    j    buildOutputLoop

endBuildOutputLoop:
    la   $t1, data_buffer
    sub  $t6, $t0, $t1      # output length in bytes

    li   $v0, 13            # open output file
    lw   $a0, 12($sp)
    li   $a1, 1
    li   $a2, 0
    syscall
    move $t7, $v0

    li   $v0, 15            # write output file
    move $a0, $t7
    la   $a1, data_buffer
    move $a2, $t6
    syscall

    li   $v0, 16            # close output file
    move $a0, $t7
    syscall

    lw   $s6, 20($sp)
    lw   $s7, 24($sp)
    lw   $ra, 28($sp)
    addi $sp, $sp, 32
    jr   $ra
