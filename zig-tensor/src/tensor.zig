//! Simple 2D tensor struct with basic math and activations operations
const std = @import("std");

pub const Tensor = struct {
    rows: usize,
    cols: usize,
    data: []f32,

    pub fn init(allocator: std.mem.Allocator, rows: usize, cols: usize) !Tensor {
        const buf = try allocator.alloc(f32, rows * cols);
        @memset(buf, 0);
        return Tensor{ .rows = rows, .cols = cols, .data = buf };
    }

    pub fn deinit(self: *Tensor, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }

    pub fn get(self: Tensor, i: usize, j: usize) f32 {
        return self.data[i * self.cols + j];
    }

    pub fn set(self: Tensor, i: usize, j: usize, val: f32) void {
        self.data[i * self.cols + j] = val;
    }

    // math

    pub fn add(self: Tensor, other: Tensor, allocator: std.mem.Allocator) !Tensor {
        if (self.rows != other.rows or self.cols != other.cols) {
            return error.DimensionMismatch;
        }

        var result = try Tensor.init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = self.data[i] + other.data[i];
        }

        return result;
    }

    pub fn mul(self: Tensor, other: Tensor, allocator: std.mem.Allocator) !Tensor {
        if (self.cols != other.rows) {
            return error.DimensionMismatch;
        }

        var result = try Tensor.init(allocator, self.rows, other.cols);
        for (0..self.rows) |i| {
            for (0..other.cols) |j| {
                var sum: f32 = 0;
                for (0..self.cols) |k| {
                    sum += self.data[i * self.cols + k] * other.data[k * other.cols + j];
                }
                result.set(i, j, sum);
            }
        }

        return result;
    }

    pub fn dot(self: Tensor, other: Tensor, allocator: std.mem.Allocator) !Tensor {
        const self_len = if (self.rows == 1) self.cols else if (self.cols == 1) self.rows else 0;
        const other_len = if (other.rows == 1) other.cols else if (other.cols == 1) other.rows else 0;

        if (self_len == 0 or other_len == 0 or self_len != other_len) {
            return error.DimensionMismatch;
        }

        var sum: f32 = 0;
        for (0..self_len) |i| {
            sum += self.data[i] * other.data[i];
        }

        var result = try Tensor.init(allocator, 1, 1);
        result.data[0] = sum;
        return result;
    }

    pub fn scale(self: Tensor, scalar: f32, allocator: std.mem.Allocator) !Tensor {
        var result = try Tensor.init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = self.data[i] * scalar;
        }
        return result;
    }

    pub fn scaleInPlace(self: Tensor, scalar: f32) void {
        for (0..self.data.len) |i| {
            self.data[i] *= scalar;
        }
    }

    // activation

    pub fn map(self: Tensor, allocator: std.mem.Allocator, func: fn (f32) f32) !Tensor {
        var result = try Tensor.init(allocator, self.rows, self.cols);
        for (0..self.data.len) |i| {
            result.data[i] = func(self.data[i]);
        }
        return result;
    }

    fn reluFn(x: f32) f32 {
        return if (x > 0) x else 0;
    }

    fn sigmoidFn(x: f32) f32 {
        return 1.0 / (1.0 + std.math.exp(-x));
    }

    fn tanhFn(x: f32) f32 {
        return std.math.tanh(x);
    }

    fn leakyReluFn(x: f32) f32 {
        return if (x > 0) x else 0.01 * x;
    }

    pub fn relu(self: Tensor, allocator: std.mem.Allocator) !Tensor {
        return self.map(allocator, reluFn);
    }

    pub fn sigmoid(self: Tensor, allocator: std.mem.Allocator) !Tensor {
        return self.map(allocator, sigmoidFn);
    }

    pub fn tanh(self: Tensor, allocator: std.mem.Allocator) !Tensor {
        return self.map(allocator, tanhFn);
    }

    pub fn leakyRelu(self: Tensor, allocator: std.mem.Allocator) !Tensor {
        return self.map(allocator, leakyReluFn);
    }
};
