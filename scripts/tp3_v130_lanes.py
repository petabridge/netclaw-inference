"""Reviewed 1214 lanes and spill-grid adaptations for the pinned TP3 v130 inputs."""


def resolve(name, data, checked):
    if name == "zig/src/families/dsv41/spill_p6_test.zig":
        checked(data, "2ac33675217740a9cfc6d427a892ea70ddbe99f68825950852b8aeb9074cadca", name)
        # A logical checkpoint spans two 2048-token physical packing blocks.
        result = (data.replace(b"2,048 grid", b"4,096 grid")
                  .replace(b"1,144 rows to 6,144", b"3,192 rows to 8,192")
                  .replace(b"usize, 1144", b"usize, 3192")
                  .replace(b"usize, 2048), lanes.chunkLen", b"usize, 4096), lanes.chunkLen")
                  .replace(b"lanes.chunkLen(6144,", b"lanes.chunkLen(8192,")
                  .replace(b"alignBackward(last_end, 2048)", b"alignBackward(last_end, 4096)"))
        return checked(result, "bd5de07195119a306367daac031ed6e176e94a46f672d2184ee900b87fb62075", "resolved spill_p6_test.zig")
    if name != "zig/src/families/dsv41/lanes.zig":
        raise ValueError(f"unexpected lanes input: {name}")
    checked(data, "b8f77a5d66e6ceba59ff497c9419aa7a027baacc57b17c5d337b86f929165c94", name)
    lines = data.splitlines(keepends=True)

    # One-based inclusive ranges in this exact merge. Keep the rank_wire v2
    # discriminator at 10 and move upstream's extent operation to 12 on all
    # ranks. Both acknowledgements already use the symbolic enum values.
    def span(first, last):
        return b"".join(lines[first - 1:last])

    result = b"".join([
        span(1, 24), span(26, 27), span(29, 30), span(32, 52),
        b"/// All ranks must use the same frame table. Keep spill's rank_wire at 10.\n",
        span(59, 59).replace(b"rank_wire = 10", b"rank_wire = 10, snap_drop_many = 11, extent_move = 12"),
        span(60, 63), span(65, 266),
        # Keep upstream pressure metadata and the pb2 retention and restore state.
        span(270, 278),
        b"    restores: u64 = 0,\n    last_use: u64 = 0,\n    loss_reason: u8 = 0,\n",
        b"    continuation_at: u64 = 0,\n    continuation_state: u64 = 0,\n",
        b"    adaptive_density: u32 = 0,\n    adaptive_at: u64 = 0,\n    first_completed_at: u64 = 0,\n",
        span(279, 340), span(342, 627),
        # Image rows before the cached cut are already materialized. Leave
        # their dead Engram positions intact. Retain text-only interleave.
        span(632, 633), span(635, 673), span(679, 681), span(683, 688),
        span(692, 692), span(694, 763),
        span(764, 764).replace(b"2,048", b"4,096"), span(765, 797),
        span(801, 808), span(810, 1266),
        # Moving a spill-backed extent would bypass its generation guards.
        # Fall back to retention placement, which also excludes loading slots.
        b"            if (self.spill == null and self.pressure_planner) {\n",
        span(1269, 1278), span(1283, 1283), span(1285, 1289),
        span(1291, 1291), span(1293, 1294), span(1296, 1327),
        span(1329, 1329), span(1331, 1333), span(1335, 1358),
        span(1360, 1361), span(1363, 1372), span(1374, 1415),
        b"            if (sn.loading) return error.BadDropBatch;\n",
        span(1416, 1417),
        # Guard every pending small-state capture before a batch frees its
        # device buffers, as for single drops. Followers guard before ACK.
        b"        if (self.spill) |t| for (saved) |p| {\n",
        b"            const sn: *Snap = @ptrCast(@alignCast(p));\n",
        b"            t.dropSnap(sn.id);\n        };\n",
        span(1418, 1745), span(1750, 1750), span(1748, 1748),
        b"            12 => .extent_move,\n",
        span(1752, 1886), span(1888, 1897),
        b"                    if (spill) |sd| sd.dropSnap(id);\n",
        span(1898, 1907),
        b"                if (spill != null) return error.BadFrame;\n",
        span(1908, 1921), span(1924, 1932), span(1934, 2022),
        # The old retention test used an undefined Lanes and now reads
        # pressure_planner. Use the same initialized defaults as other tests.
        b"    var l: Lanes = .{ .gpa = std.testing.allocator, .m = &m, .peer = null };\n",
        span(2028, 2241), span(2243, 2317),
        b'test "4096 compute rows retain 2048 physical KV quantum and 32768 growth" {\n',
        b"    try std.testing.expectEqual(@as(usize, 4096), model.chunk_rows);\n",
        span(2320, 2322), b"}\n\n", span(2324, 2364),
        b"    try std.testing.expectEqual(@as(u8, 11), @intFromEnum(Kind.snap_drop_many));\n",
        b"    try std.testing.expectEqual(@as(u8, 12), @intFromEnum(Kind.extent_move));\n",
        b"    try std.testing.expectEqual(@as(usize, 4096), spill_grid);\n",
        *lines[2364:2388], *lines[2389:],
    ])
    return checked(result, "037327c5c1ef7505e812fb13e8c8ac859226e50d1da8bcd0060491a54ab5e12d", "resolved lanes.zig")
