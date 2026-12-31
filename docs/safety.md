# Safety

What you can rely on, and what you cannot.

## Numbers

- A number never changes silently. If one does not fit the type that you ask for, that is an error. Only floats are
  rounded, when you ask for smaller ones.
- An answer never has numbers that nobody wrote, unless the format says so: an element that nobody has written has the
  fill value of its dataset.
- With 1 or 64 threads, an answer is the same.

## Damaged and malicious files

A file from somebody else can be damaged, or made to do harm. torchhdf5 is written in Rust, and the few functions that
work with plain pointers say why they are right. A damaged file gives an error: no crash, no memory that belongs to
something else, and not gigabytes of memory for a file of a few bytes. Damage that no checksum covers, such as another
bit in a plain number, cannot be seen by anybody. Write with `checksum=True` if that matters.

If you change a damaged file and get an error, the file is as it was before.

There is no code in what `h5.save` writes, and `h5.load` runs none.

Plugins for the HDF5 library are written in C, and what they do with damaged data is up to them. torchhdf5 only loads them if
a program asks for it: with `import hdf5plugin`, with `h5.load_filters`, or with the variable `HDF5_PLUGIN_PATH`.

A file can lead to other files. By default, those are only files in its own folder, see [Links](reading.md#links).

This is tested with a fuzzer, with many thousands of files that were damaged on purpose, and with the damaged files that
made other libraries crash. For healthy files, h5py and torchhdf5 make the same random changes, to new files and to those of
programs of the last twenty years, and then both files have to be equal.

## Files that change

Another program may write to a file while you read it. Everything that one call returns belongs to one version of the
file: the names in a group, the attributes, the numbers and texts of a dataset, a batch of `Samples`, and all that
`load`, `load_anndata`, `load_frame`, `load_matlab` and `load_keras` bring. For that, torchhdf5 looks at the times of
the file after each call. If somebody has written to it meanwhile, it reads everything again, until nobody writes, or
until the same comes out for a while. If a program writes over the file without any pause, there is an error after two
seconds. [Windows](#windows) and [macOS](#macos) do not always tell that somebody writes.

A program can write to a file in the order in which others can read it at the same time (SWMR): h5py after
`file.swmr_mode = True`, and torchhdf5 after `file.share()`. Then nobody has to wait for a moment without a write, also if
the program never takes a break, and each call can end at a later row than the one before. Such a call may find some more
rows in one dataset than in another one, because the program writes one after the other. Rows that were there stay right.

While a program with the HDF5 library has a file open to write, parts of it are only in the memory of that program. So it
is an error to open such a file, as in h5py. `while_written=True` opens it anyway. That is right if the program lets
others read (SWMR), or if it writes nothing at the moment.

How does one know? Whoever changes a file has a lock of the system on it, and some files also have a mark in them. If a
program was killed, the mark stays. If you know that nobody has the file open, `h5.File(path, "r+", while_written=True)`
takes it away. Some network file systems have no locks, or wait for them for ever. `locking=False` does without them, and
so does the variable `HDF5_USE_FILE_LOCKING=FALSE`, which the HDF5 library knows too.

A file that torchhdf5 changes is complete at any time, so `while_written=True` is always right for it. Programs with the
HDF5 library can read it meanwhile after `file.share()`, see [Writing](writing.md#while-others-read-it).

What is open sees the new numbers. A dataset keeps the shape that it had when it was opened, and `dataset.refresh()`
gives it the new one. Its name counts: if a program puts another dataset in its place, that one is read, and it is an
error if this has other numbers or fewer rows. What `Decoded` and `SparseRows` know about it, such as a scale or where
the rows end, is read again then, so numbers never get the scale of another version.

Some changes cannot be seen from here. h5py and others write a file in many steps, and between two of them it can be
incomplete for a moment. And the times say nothing if a program writes over old bytes through mapped memory or with
`O_DIRECT`. It is best to write a new file and give it its name when it is complete, as `h5.save` and `h5.Writer` do.

Long plain arrays that are in memory already are copied from where the system shows the file, which is quicker than to
read them. If the file is cut off at this moment, the system sends the signal SIGBUS. So the first such read puts a
handler for it in front of the one that is there, and hands on everything that has nothing to do with these files.

## Windows

- Nobody can delete a file that is open, or give another one its name. So close it, best with
  `with h5.File(...) as file:`.
- If a program writes over a file and keeps it open, Windows only tells others when it closes the file. Until then,
  torchhdf5 cannot notice it, and what it returns can be old, or a mix of both versions. With `while_written=True`, each
  call reads everything until the same comes several times in a row. That is slower, and right for rows that a program adds.
  If it writes over old numbers, they can still be a mix, if one write takes so long that each look sees the same half of
  it.
- While a program with the HDF5 library changes a file, nobody else can read it, also not with `locking=False`, unless it
  lets others read (SWMR). While such a program reads a file, nobody can write to it, also not a program that lets others
  read. So whoever follows a file with h5py opens it with `h5py.File(path, swmr=True, locking=False)` there. All of that
  gives errors, and never wrong numbers. torchhdf5 does not stop anybody like this.
- A file from somebody else can lead to another computer, and whoever only looks for that file tells the other computer
  who the user is. So torchhdf5 does not even look, unless it was opened with `other_files="anywhere"`.
- Long arrays are read, and not copied from where the system shows the file. Nobody has measured the speed yet.

## macOS

If a program writes over old bytes of a file at the very moment when others read them, macOS can give out some old and
some new ones, and the times of the file only tell when the write is complete. Then what torchhdf5 returns can be a mix of
both, or an error that the file is damaged. Linux does not do that. So replace a file with a new one, as
`h5.save` and `h5.Writer` do, and everybody gets one version of it on every system.

## Programs that stop

`h5.Writer` and `h5.save` give a file its name when all of it is written. `h5.File(path, "r+")` makes each change in one
step, so a program that is killed leaves the file as it was before the change or after it. See
[Writing](writing.md#if-the-program-stops), also for what that does not cover.

## Threads and processes

- An object can be used by several threads at the same time.
- After a fork, a child process can read what was open before. It cannot change files: those belong to the parent, and
  are written to the disk before the fork.
- Files, groups, datasets and `Samples` can be pickled. The other process opens the file again, to read it.
- A read uses all processors that the process may have, and one in a worker of a `DataLoader`. `threads=` changes that.
- One program at a time can change a file. Others can read it, if they use torchhdf5 or if the file is shared.
