"""File-backed factual rows with an in-memory tail for delayed labels."""

import pickle
from pathlib import Path


class FactualSpool:
    def __init__(self, directory: Path, tail=None):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.chunks: list[tuple[str, int, int]] = []
        self.count = 0
        self.tail = [] if tail is None else tail

    def append(self, row):
        self.tail.append(row)

    def flush(self):
        # Pending queue entries still hold these row dictionaries by reference.
        stop = len(self.tail)
        while stop and "label" not in self.tail[stop - 1]:
            stop -= 1
        for start in range(0, stop, 10_000):
            rows = self.tail[start : min(start + 10_000, stop)]
            name = f"{len(self.chunks):08d}.pickle"
            with (self.directory / name).open("wb") as stream:
                pickle.dump(rows, stream, protocol=5)
            self.chunks.append((name, self.count, len(rows)))
            self.count += len(rows)
        del self.tail[:stop]

    def __len__(self):
        return self.count + len(self.tail)

    def __iter__(self):
        return self._rows(0, len(self))

    def __getitem__(self, position: slice):
        first, stop, step = position.indices(len(self))
        if step != 1:
            raise ValueError("Factual rows require a contiguous slice")
        return list(self._rows(first, stop))

    def _rows(self, first, stop):
        if first >= stop:
            return
        for name, start, count in self.chunks:
            if stop <= start:
                break
            if first < start + count:
                with (self.directory / name).open("rb") as stream:
                    rows = pickle.load(stream)
                yield from rows[max(first - start, 0) : stop - start]
        if stop > self.count:
            yield from self.tail[max(first - self.count, 0) : stop - self.count]
