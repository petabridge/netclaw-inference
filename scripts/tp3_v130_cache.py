"""Pinned TP3 v130 cache resolutions. Slices refer to the reviewed merge-file output."""


def resolve(name, data, checked):
    if name == "zig/src/core/lane_host.zig":
        checked(data, "18555c0d207c71ca3ca9419bfd27d191b5b489458a2786fc48f1662e8020729b", name)
        m = data.splitlines(keepends=True)
        # pb2 already supplies a request-owned content key in chat.zig. Use it
        # consistently for parking, lookup, resume and keep. Do not re-key in
        # the engine or override the server's image-cache opt-out.
        out = b"".join([
            *m[:15], *m[16:128],  # remove image_key import
            *m[150:156], *m[157:178],  # lineage fields, no second owned key
            *m[190:197],
            b"            if (job.host.cache) |store| _ = store.keepRequestScopedWith(job.request.cache_namespace, ids, at, s, job.request.chunks, &job.cache_request, info);\n",
            *m[199:208], *m[211:223],  # reset lineage on failed reuse
            b"            if (job.stream.reuse_failed or ok) store.resumedRequest(e, keyOf(job.request), ok, &job.cache_request);\n",
            *m[225:439], *m[441:448], m[449],  # completion accounting and lineage release
            *m[451:575],
            b"        if (!cacheable(r)) if (h.cache) |store| store.noteImageBypass(r.prompt.len);\n",
            m[589], m[593], *m[595:838], *m[839:],  # retry keeps the borrowed key
        ])
        return checked(out, "164ff7f3e59ba12ab6bf44d34fb89d000a7938e3fafa693cece2ed5cc5497403", name)
    if name == "zig/src/core/prompt_cache.zig":
        checked(data, "a0a5bf87766f71e6999a8ee9c93e88ffb96e53b4f4db90c0511e904c5374a8d2", name)
        m = data.splitlines(keepends=True)
        out = b"".join([
            *m[:960],
            # actualMarks normalizes before fitting. Only unnormalized marks
            # still need pb2's conversion from a requested cut to the grid.
            b"            if (s.normalize_marks and s.family.vtable.map_mark != null) {\n",
            *(b"    " + line for line in m[961:964]),
            b"                continue;\n            }\n",
            *m[965:972], *m[973:983],
            *m[984:1001],  # v130 compatible reservations
            b"        while (s.held +| s.restoring_bytes +| need > s.budget) {\n",
            *m[1006:1108],
            *m[1109:1113],  # upstream keepRequestScoped
            b"        return s.keepRequestScopedWith(namespace, prompt, at, owner, starts, request, .{});\n    }\n",
            *m[1116:1126],  # pb2 keepWith and keepScopedWith
            b"        return s.keepRequestScopedWith(namespace, prompt, at, owner, starts, null, info);\n    }\n\n",
            b"    pub fn keepRequestScopedWith(s: *Store, namespace: Namespace, prompt: []const u32, at: u32, owner: ?*anyopaque, starts: []const u32, request: ?*const RequestState, info: KeepInfo) bool {\n",
            *m[1127:1167], m[1168], m[1170],  # dedup metrics and group
            *m[1172:1219], m[1220], *m[1222:1230],  # save timing and lineage copy
            *m[1231:],
        ])
        return checked(out, "94a55c48ab8392609f975862cfc16c6f885b275cb93d997987b6ad571e5a3c62", name)
    if name == "zig/src/core/lane_host_image_test.zig":
        checked(data, "75f2f89fe2a6d1903b12fff3553b75f95249cb114ed527da2ecb60ab069137c8", name)
        # Simulate server-provided keys using v130's high-bit key helper.
        # Keep every original assertion, including cross-client isolation.
        m = data.splitlines(keepends=True)
        for line, tokens, image in [(81, b"&t1", b"red"), (99, b"t2.items", b"red_again"), (115, b"t2.items", b"blue")]:
            prefix = b"    const " + image
            m[line - 1] = b"".join([
                prefix + b'_ds = try @import("image_key.zig").digests(gpa, &' + image + b");\n",
                b"    defer gpa.free(" + image + b"_ds);\n",
                prefix + b'_key = try @import("image_key.zig").make(gpa, ' + tokens + b", &" + image + b", " + image + b"_ds);\n",
                b"    defer gpa.free(" + image + b"_key);\n",
                m[line - 1].replace(b".images =", b".cache_key = " + image + b"_key, .images ="),
            ])
        m[131] = m[131].replace(b".images =", b".cache_key = red_again_key, .images =")
        return checked(b"".join(m), "33866f9def4a7f35e2473bdffead694a1ac7289f40f7dab869a8514046f8ff0c", name)
    raise ValueError(f"unexpected cache resolution target: {name}")
