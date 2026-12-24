"""Keep the upstream startup deadlines and the spill protocol's separate timeout contract."""


def resolve(name, data, checked):
    if name.endswith("/lanes_main.zig"):
        checked(data, "1c9ad012eaa03fed3b54d64be65c2fbcae82a3bd52c96a6bb1066718ba912f72", name)
        # The parser already accepts both sets of switches.
        lines = data.splitlines(keepends=True)
        usage = lines[25].replace(b"[--pool P]", b"[--pool P] [--prompt-context C]")
        result = b"".join([*lines[:22], usage, *lines[26:39], *lines[40:]])

        return checked(result, "1791a44b89e27d0171c68eeb948b55b1cd139595ebcde8aaa85c14b0ec4d78ba", name)

    checked(data, "a052a47f3f012b5a1f04c2aa1f6b68336f713ccf53b1f0adc1257bbe8b9ede8a", name)
    # Both additions share closing braces in the three-way diff. Keep each
    # implementation intact, including its own error type and partial-frame tests.
    lines = data.splitlines(keepends=True)
    result = b"".join([
        *lines[:178], *lines[179:216], *lines[256:260],  # sendDeadline
        *lines[217:255], *lines[256:343],               # readAllBy
        *lines[344:372], b"}\n\n", *lines[373:408], *lines[409:],
    ])
    return checked(result, "d364871d7eb13dffa70b08f348ef7372528c01473b871b7be5bf6ca207d77c3a", name)
