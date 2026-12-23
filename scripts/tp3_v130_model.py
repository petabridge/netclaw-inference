"""Pinned three-way resolutions for the DeepSeek 1214 model and native entry point."""


def resolve(name, data, checked):
    if name == "zig/src/families/dsv41/model.zig":
        checked(data, "8466d3a42c9bc249f894b1a2bc394d7382f5c1c0af60111ea8bc1c03694e7420", name)
        m = data.splitlines(keepends=True)
        lines = [
            *m[:205],
            # The local spill implementation relies on clipping at the replay boundary.
            # Fail closed on an explicit opt-out instead of reading old slot keys.
            b'        if (std.c.getenv("TF_DS_REPLAY_FLOOR")) |v| {\n',
            b'            if (!std.mem.eql(u8, std.mem.span(v), "1")) return error.ReplayFloorRequired;\n',
            b"        }\n",
            b"        prompt.replay_floor = true;\n",
            # Model.open starts with undefined, so struct defaults do not run.
            b"        m.fill_seq = &.{};\n",
            b"        m.ahead = null;\n",
            b"        m.clk_ph = @splat(0);\n",
            b"        m.clk_cnt = @splat(0);\n",
            b"        m.clk_rounds = 0;\n",
            *m[206:488],
            *m[489:499],    # graph group registration and retirement
            *m[500:503],    # spill layout self-check on every rank
            *m[504:1321],
            m[1322],        # fail closed on a graph controller error
            m[1324],        # join Engram read-ahead before sharing host buffers
            *m[1326:1439],
            *m[1440:1636],  # row state checks and workspace tests
            b"}\n\n",       # each side used the common final test brace
            *m[1637:1875],  # spill geometry and replay tests
            *m[1876:],
        ]
        data = b"".join(lines)
        # Each logical checkpoint is two packing blocks. Physical placement and
        # movement use cache_quantum, including bases halfway into a prompt chunk.
        # Keep the startup seed and self-check at exactly one physical block.
        for field in (
            b"spill.Geometry.of(m.eng.c, chunk_rows",
            b"spill.Geometry.of(&sh.cfg, chunk_rows",
            b"spill.Generations.init(gpa, m.caches.cap, chunk_rows",
            b"if (v % chunk_rows != 0) return error.BadRange;",
            b"const per = chunk_rows / rp.ratio * rp.row;",
            b"const at = chunk_rows;",
            b"const bases = [_]usize{ 0, chunk_rows, 2 * chunk_rows };",
            b"if (m.caches.cap < 3 * chunk_rows)",
        ):
            data = data.replace(field, field.replace(b"chunk_rows", b"cache_quantum"))
        data = data.replace(b"at % 2048 == 0", b"at % 4096 == 0")
        data = data.replace(b"2048-token chunks from", b"4096-token chunks from")
        data += b"""
test "TP3 spill packer handles a checkpoint based halfway into a prompt chunk" {
    var sh: SpillShell = undefined;
    try sh.init(3 * 43136, true, 4);
    const l = try sh.m.spillLayout();
    try std.testing.expectEqual(@as(usize, 2048), l.geo.block_tokens);
    const count = try l.blocks(chunk_rows);
    try std.testing.expectEqual(@as(usize, 2), count);
    try std.testing.expectEqual(@as(usize, 3_645_440), count * l.block_bytes);
    var g = try sh.m.spillGenerations(std.testing.allocator);
    defer g.deinit(std.testing.allocator);
    const pk = sh.m.spillPacker(&l, &g);
    const r = try g.reserve(cache_quantum, cache_quantum + chunk_rows);
    try pk.checkBlocks(r, 0, count, count * l.block_bytes);
    g.bump(0, cache_quantum);
    try std.testing.expect(g.current(r));
    g.bump(cache_quantum, chunk_rows);
    try std.testing.expect(!g.current(r));
}
"""
        return checked(data, "168e56dc4b17f00881c7a47380caff9b0a4070c61aed6acf538ca504b21c89f0", name)
    if name == "zig/src/families/dsv41/native.zig":
        checked(data, "ac0d075db826a7eb84f96cc8c183b73bfd61e3f933bd98f22d94d7afba6985fc", name)
        n = data.splitlines(keepends=True)
        lines = [
            *n[:263],
            n[264],         # v130 snapshot hooks including batched drops and hints
            *n[268:271],    # return the spill tier, chunk grid and replay window too
            *n[272:362],
            b"        .replay_floor = prompt.replay_floor,\n",
            *n[363:380],
            b"// v130 still has no split index pass. Fingerprint the effective replay floor above.\n",
            *n[385:],
        ]
        return checked(b"".join(lines), "1f34c58b716a505049d860125c23b48695cf2edf210a8a2ad6f6c1f7d9dda9ac", name)
    raise ValueError(f"unexpected model resolution: {name}")
