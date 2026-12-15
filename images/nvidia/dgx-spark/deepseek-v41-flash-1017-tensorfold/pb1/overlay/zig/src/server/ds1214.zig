//! 1214 encoding.py tokenize_prompt: only template controls, image parts and
//! assistant grounding spans use added ids. Plain runs keep their BPE boundaries.
const std = @import("std");
const Tokenizer = @import("tokenizer").Tokenizer;
const Value = @import("json.zig").Value;
const Error = @import("model_text.zig").Error;
const Allocator = std.mem.Allocator;
pub const control = "\u{fdd0}";
pub const ground = "\u{fdd1}";
const image = "<｜deepseek_image｜>";
const grounding = [_][]const u8{ "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜/point｜>", "<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>" };

fn reserved(s: []const u8) bool {
    return std.mem.indexOf(u8, s, control) != null or std.mem.indexOf(u8, s, ground) != null;
}

// Check after tool arguments have been parsed, including schema and argument keys.
pub fn collision(v: Value) bool {
    switch (v) {
        .string => |s| return reserved(s),
        .array => |items| for (items) |item| {
            if (collision(item)) return true;
        },
        .object => |obj| {
            var it = obj.iterator();
            while (it.next()) |e| if (reserved(e.key_ptr.*) or collision(e.value_ptr.*)) return true;
        },
        else => {},
    }
    return false;
}

fn flush(a: Allocator, plain: *const Tokenizer, run: *std.ArrayList(u8), ids: *std.ArrayList(u32)) Error!void {
    if (run.items.len == 0) return;
    const tokens = plain.encode(a, run.items) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.Template;
    defer a.free(tokens);
    try ids.appendSlice(a, tokens);
    run.clearRetainingCapacity();
}

pub fn encode(a: Allocator, tok: *const Tokenizer, prompt: []const u8, images: bool) Error![]u32 {
    // Borrow the immutable vocabulary and model but skip both added-token tries.
    var plain = tok.*;
    plain.raw = .{};
    plain.normalized = .{};
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    var run: std.ArrayList(u8) = .empty;
    defer run.deinit(a);
    var assistant = false;
    var s = prompt;
    while (s.len != 0) {
        if (std.mem.startsWith(u8, s, ground)) {
            assistant = !assistant;
            s = s[ground.len..];
            continue;
        }
        var special: ?[]const u8 = null;
        if (std.mem.startsWith(u8, s, control)) {
            s = s[control.len..];
            const end = std.mem.indexOf(u8, s, control) orelse return error.Template;
            special = s[0..end];
            s = s[end + control.len ..];
        } else if (s[0] == '<') {
            if (images and std.mem.startsWith(u8, s, image)) {
                special = image;
            } else if (assistant) {
                for (grounding) |token| if (std.mem.startsWith(u8, s, token)) {
                    special = token;
                    break;
                };
            }
            if (special) |token| s = s[token.len..];
        }
        if (special) |token| {
            try flush(a, &plain, &run, &ids);
            try ids.append(a, tok.specialTokenId(token) orelse return error.Template);
        } else {
            try run.append(a, s[0]);
            s = s[1..];
        }
    }
    if (assistant) return error.Template;
    try flush(a, &plain, &run, &ids);
    return ids.toOwnedSlice(a);
}

test "only delimited controls, assistant grounding and real images get added ids" {
    const a = std.testing.allocator;
    var tok: Tokenizer = undefined;
    tok.vocab = std.StringHashMap(u32).init(a);
    defer tok.vocab.deinit();
    try tok.vocab.put("<think>", 1);
    try tok.vocab.put(grounding[0], 2);
    try tok.vocab.put(image, 3);
    const ids = try encode(a, &tok, control ++ "<think>" ++ control ++ ground ++ grounding[0] ++ ground ++ image, true);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, ids);
    try std.testing.expectError(error.Template, encode(a, &tok, control, false));
    try std.testing.expect(collision(.{ .string = "input" ++ ground }));
    try std.testing.expect(!collision(.{ .string = "<think>" }));
}
