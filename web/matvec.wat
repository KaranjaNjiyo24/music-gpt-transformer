;; out[r] = dot(W[r], x) for float32 matrices; cols must be a multiple of 16.
;; Assembled with `wat2wasm --enable-simd` and embedded as base64 in engine.js.
(module
  (import "e" "m" (memory 1))
  (func (export "matvec") (param $out i32) (param $w i32) (param $x i32) (param $rows i32) (param $cols i32)
    (local $p i32) (local $end i32)
    (local $a v128) (local $b v128) (local $c v128) (local $d v128)
    (local.set $end (i32.add (local.get $x) (i32.shl (local.get $cols) (i32.const 2))))
    (loop $row
      (local.set $a (v128.const f32x4 0 0 0 0)) (local.set $b (local.get $a))
      (local.set $c (local.get $a)) (local.set $d (local.get $a))
      (local.set $p (local.get $x))
      (loop $col
        (local.set $a (f32x4.add (local.get $a) (f32x4.mul (v128.load (local.get $w)) (v128.load (local.get $p)))))
        (local.set $b (f32x4.add (local.get $b) (f32x4.mul (v128.load offset=16 (local.get $w)) (v128.load offset=16 (local.get $p)))))
        (local.set $c (f32x4.add (local.get $c) (f32x4.mul (v128.load offset=32 (local.get $w)) (v128.load offset=32 (local.get $p)))))
        (local.set $d (f32x4.add (local.get $d) (f32x4.mul (v128.load offset=48 (local.get $w)) (v128.load offset=48 (local.get $p)))))
        (local.set $w (i32.add (local.get $w) (i32.const 64)))
        (local.set $p (i32.add (local.get $p) (i32.const 64)))
        (br_if $col (i32.lt_u (local.get $p) (local.get $end))))
      (local.set $a (f32x4.add (f32x4.add (local.get $a) (local.get $b)) (f32x4.add (local.get $c) (local.get $d))))
      (f32.store (local.get $out)
        (f32.add (f32.add (f32x4.extract_lane 0 (local.get $a)) (f32x4.extract_lane 1 (local.get $a)))
                 (f32.add (f32x4.extract_lane 2 (local.get $a)) (f32x4.extract_lane 3 (local.get $a)))))
      (local.set $out (i32.add (local.get $out) (i32.const 4)))
      (br_if $row (local.tee $rows (i32.sub (local.get $rows) (i32.const 1)))))))
