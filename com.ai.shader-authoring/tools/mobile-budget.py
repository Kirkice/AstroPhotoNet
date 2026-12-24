#!/usr/bin/env python3
"""Estimate declared shader combinations and logical frame costs, not device metrics."""

import argparse
import json
import math
import sys


BYTES_PER_SAMPLE = {
    "R8": 1, "RG8": 2, "RGBA8": 4, "BGRA8": 4,
    "R16F": 2, "RG16F": 4, "RGBA16F": 8, "R32F": 4,
    "D16": 2, "D24S8": 4, "D32F": 4,
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def fields(obj, path, names):
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected object")
    expected = set(names.split())
    if expected != obj.keys():
        raise ValueError(f"{path}: missing {sorted(expected - obj.keys())}, "
                         f"unknown {sorted(obj.keys() - expected)}")


def array(value, path, *, allow_empty=False):
    if not isinstance(value, list) or not (allow_empty or value):
        raise ValueError(f"{path}: expected {'array' if allow_empty else 'nonempty array'}")
    return value


def positive_int(obj, key, path):
    value = obj[key]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{path}.{key}: expected positive integer")
    return value


def number(obj, key, path):
    value = obj[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{path}.{key}: expected finite nonnegative number")
    return value


def pixels(obj, path):
    return positive_int(obj, "width", path) * positive_int(obj, "height", path)


def variants(groups, path):
    count = 1
    keywords = set()
    for i, options in enumerate(array(groups, path, allow_empty=True)):
        group = f"{path}[{i}]"
        off = False
        for option in array(options, group):
            if not isinstance(option, str) or not option or any(c.isspace() for c in option):
                raise ValueError(f"{group}: expected keyword or '_'")
            if option == "_":
                if off:
                    raise ValueError(f"{group}: duplicate off option")
                off = True
            elif option in keywords:
                raise ValueError(f"{group}: repeated keyword {option!r} in pass")
            else:
                keywords.add(option)
        count *= len(options)
    return count


def traffic(access, path):
    fields(access, path, "width height format samples reads writes")
    fmt = access["format"]
    if not isinstance(fmt, str) or fmt not in BYTES_PER_SAMPLE:
        raise ValueError(f"{path}.format: unsupported {fmt!r}")
    size = pixels(access, path) * BYTES_PER_SAMPLE[fmt] * positive_int(access, "samples", path)
    return size * number(access, "reads", path), size * number(access, "writes", path)


def summary(count, reads, writes, overdraw, fps):
    # Round only after accumulation; the declared combination count is exact.
    return {
        "variantUpperBound": count,
        "logicalReadBytesPerFrame": float(f"{reads:.3g}"),
        "logicalWriteBytesPerFrame": float(f"{writes:.3g}"),
        "logicalBytesPerFrame": float(f"{reads + writes:.3g}"),
        "logicalGBPerSecond": float(f"{(reads + writes) * fps / 1e9:.3g}"),
        "screenOverdraw": float(f"{overdraw:.3g}"),
    }


def estimate(data):
    fields(data, "$", "width height fps passes")
    screen = pixels(data, "$")
    fps = positive_int(data, "fps", "$")
    results = {}
    total_count = total_reads = total_writes = total_overdraw = 0
    for i, item in enumerate(array(data["passes"], "passes")):
        path = f"passes[{i}]"
        fields(item, path, "name keywordGroups width height executions coverage layers accesses")
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name in results:
            raise ValueError(f"{path}.name: expected unique nonblank pass name")
        count = variants(item["keywordGroups"], path + ".keywordGroups")
        executions = positive_int(item, "executions", path)
        coverage = number(item, "coverage", path)
        layers = number(item, "layers", path)
        if coverage > 1 or layers < 1:
            raise ValueError(f"{path}: expected coverage in [0,1] and layers >= 1")
        overdraw = pixels(item, path) / screen * coverage * layers * executions
        reads = writes = 0
        for j, access in enumerate(array(item["accesses"], path + ".accesses", allow_empty=True)):
            r, w = traffic(access, f"{path}.accesses[{j}]")
            reads += r * executions
            writes += w * executions
        results[name] = summary(count, reads, writes, overdraw, fps)
        total_count += count
        total_reads += reads
        total_writes += writes
        total_overdraw += overdraw
    return {
        "source": "assumptions_only",
        "passes": results,
        "total": summary(total_count, total_reads, total_writes, total_overdraw, fps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 assumptions JSON file, or - for stdin")
    args = parser.parse_args()
    try:
        if args.input == "-":
            raw = sys.stdin.buffer.read()
        else:
            with open(args.input, "rb") as stream:
                raw = stream.read()
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object)
        print(json.dumps(estimate(data), allow_nan=False, indent=2))
    except (OSError, ValueError, OverflowError, RecursionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
