# WalshLM version 1

The versioned [NumPy reference](walshlm/codec.py) defines the byte format. Everything below refers to projection weights. The primary layouts store one FP32 gain per **matrix** and a fixed payload per block. The archive maps a tensor name, for example `model.layers.0.mlp.down_proj.weight`, to a one-dimensional uint8 safetensor. Its first four bytes are the little-endian FP32 gain. A manifest records the original shape in output-by-input order. Traverse output rows in order and split each row into consecutive groups of input columns. Pad at the end of the row with zero weights if needed and discard padded columns after reconstruction. The SmolLM2 projections in this study have no partial groups.

| Mode | Weights | Payload, in order | Bytes per group |
|---|---:|---|---:|
| Original and matched NVFP4 `nv` | 16 | unsigned scale index, 16 four-bit codes | 9 |
| `w4` | 32 | uint16 selector, 32 four-bit codes | 18 |
| `pair` | 32 | uint16 selector, 16 five-bit codes | 12 |
| `w2` | 32 | uint16 selector, 32 two-bit codes | 10 |
| Experimental `d4` | 32 | uint16 selector, eight eight-bit codes | 10 |
| Experimental `d4x` | 32 | uint8 selector, eight nine-bit codes | 10 |

All integers are little-endian. The first symbol starts at the least significant bit of the first byte after the selector or scale. Append subsequent symbols in increasing order with no gaps. A five-bit symbol can straddle two bytes. For a symbol of width `b`, extract bits `[b*j,b*(j+1))` from the unsigned little-endian coefficient field, starting with j = 0. No terminator or per-row metadata.

## NVFP4

The scale byte indexes positive E4M3FN in the range 0 to 126, including zero. Values above 126 are invalid. The mantissa is the low three bits, the exponent is the next four. The scale equals the matrix gain times the decoded value. The sign of a weight comes from bit 3 of its four-bit code. Bits 0 to 2 select the magnitude from `[0, .5, 1, 1.5, 2, 3, 4, 6]`. The nearest absmax reference uses a matrix gain equal to the maximum absolute weight divided by 2,688, or one for an all-zero matrix. Both nearest conversions use ties to even. Matched refinement tries candidate scale bytes 1 through 126 and keeps the existing representation as an option. On AMD this is a software weight decoder.

## Signed Walsh layouts

Let the selector's low byte be r and its high byte be l. The sign vector concatenates row l of the first sign table and row r of the second. Use spacing slot `(l+r) & 15`. For d4x derive l as `(157*r+53) & 255` and use slot `r & 15`. Both 256 by 16 sign tables are fixed algorithm constants. Generate the single ordered array with NumPy `Generator(PCG64(48519)).integers(0,2,(2,256,16))*2-1`. The sixteen spacings per mode are the exact `STEPS` values in the reference. The step is the selected spacing multiplied by the matrix gain. The primary fits use the RMS of the source matrix for the gain, rounded to FP32.

The unnormalized Walsh matrix W has entries plus one when the population count of `i & j` is even and minus one otherwise, with indices 0 through 31. Given a row of transformed coefficients z, the decoded weight at column j is

```text
sign[j] * step * sum(z[i] * W[i,j] for i in 0..31) / sqrt(32)
```

* For w4 subtract 7.5 from each unsigned symbol. For w2 subtract 1.5.
* For pair, let v be the low three bits of symbol i. Its two absolute values are `floor(v/3)+0.5` and `(v mod 3)+0.5`. Bits 3 and 4 indicate negative signs respectively. The two values occupy positions i and i+16. The pair (2.5, 2.5) is excluded.
* For d4 and d4x concatenate eight 4-coordinate vectors from the public 256- or 512-entry table. Generate the first half by enumerating integer tuples in [-5,5]⁴ with even sum and strictly positive first nonzero coordinate, sorted first by squared norm then lexicographically. Take the required prefix and append its negatives in order. This finite set excludes the origin.

Use the reference operation order for conformance. Round the result to FP32 and then BF16. The packed accelerators can change the order of reductions. Values near zero are checked with the tolerance in [the protocol](PROTOCOL.md). The reference encoding of mathematical zeros and the handling of rounding ties are tested separately.

## Container accounting

`packed.safetensors` contains all projections, the BF16 token embedding, and all unchanged BF16 norms. The output head shares the embedding. The loader reestablishes tying and checks pointer equality. The JSON manifest lists the mode, shapes, payload and file sizes, source provenance, and file hashes. GGUF stores the scalar gains as separate F32 tensors. Its Q and K row order follows the pinned converter, and the norm values are widened to F32. Count GGUF metadata and alignment on disk. A stock loader lacks the experimental types.

For a uniform layout with group size g and width b bytes the charged size is the sum of `4 + rows * ceil(columns/g) * b` over projection matrices. In the mixed-rate ablation a single tag byte precedes each complete projection in sorted order. Tags 0, 1 and 2 mean w2, pair and w4 respectively. The binary in that experiment stores projections only. The original matrix names and shapes determine the record boundaries. To compare whole models, also charge the uncompressed unique tensors. Do not equate any nominal projection rate with bits per unique model parameter or measured GPU allocation.

## Range treatments

Each of w4, pair and w2 can carry a suffix. Both formats keep the four-byte matrix multiplier and the same number of coefficient bytes. The base mode alone never implies a range extension. The manifest selects the decoder explicitly.

### Fixed selector with wider range

With `-wide` the bytes and sign rules are unchanged. Compute the normal slot s. For s = 15 multiply the normal spacing by `2**(max(0, floor(left/16)-3)/3)`, where left is the high selector byte. All 15 other slots are unchanged. This partitions the last slot into 1,024 selectors with the old spacing and 256 selectors for each of 12 new spacings.

### Dynamic allocation within a page

With `-page`, group adjacent blocks in row-major order into pages of 32 blocks, each block representing 32 weights. All study matrices have an integral page count. A page may cross a row boundary. Decode in the original order before any row permutation. This experimental format requires an integral number of pages.

The first 64 bytes of each page hold a bit stream, least significant bit first. The remaining bytes concatenate the 32 coefficient arrays using the base layout without selectors. Page sizes are 576, 384 and 320 bytes at 4.5, 3 and 2.5 bits. The directory costs zero bytes. Seek to `4 + page_index * page_bytes` relative to the start of the projection.

* If bit 0 is clear, read one 15-bit selector and 31 normal 16-bit selectors. All exponents are zero.
* Otherwise read a 32-bit bitmap in group order. Its population n must be positive. Let `q, r = divmod(479 - 4*n, 32)`. Read the first r selectors with q+1 bits, then the remaining selectors with q bits. Zero-extend each to 16 bits.
* Read n four-bit values in group order for marked groups. The range exponent is the stored value plus one. Unmarked groups use exponent zero. This consumes exactly 512 bits including the marker, bitmap and exponent values.
* Reconstruct with the original spacing multiplied by `2**(exponent/3)`. The sign and coefficient rules remain unchanged.

Neither format stores corpus statistics, the search index or a model-specific table. The width checks and a second independent bit reader are in tests/test_page.py. The Triton implementation extracts the population and rank directly in the kernel. Keep compute overhead and memory use separate from the byte calculation.
