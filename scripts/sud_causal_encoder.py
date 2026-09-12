#!/usr/bin/env python3
"""`sud.CausalMaxoutWindowEncoder.v1` -- the shipped en tok2vec encoder, but causal.

WHY THIS EXISTS. The shipped parser's tok2vec encoder (`spacy.MaxoutWindowEncoder.v2`, the one
`configs/config.cfg` names) convolves over a SYMMETRIC window at every one of its `depth` layers:
`expand_window(window_size)` concatenates `window_size` tokens on EACH side before the Maxout. After
`depth` layers the receptive field is `window_size * depth` tokens in both directions -- 4 words
ahead as well as behind, at `width=96 window_size=1 depth=4`. So even though the ARC-EAGER transition
system only ever attaches a word once it is on the stack or at the buffer front, every word's vector
already carries a few words of right context baked in before parsing starts. This architecture
removes exactly that: the encoder end of the pipeline, same width/depth/window_size/maxout_pieces,
rebuilt so no layer ever reads a future token. Nothing else in the config changes -- same embed
(`spacy.MultiHashEmbed.v2`), same tagger, same `spacy.TransitionBasedParser.v2` (arc-eager, with its
own buffer lookahead B0/B1 unchanged -- this only touches what each token's OWN vector is built
from, not what the transition system's state features are allowed to read).

THE CAUSAL WINDOW. `causal_expand_window(window_size=nW)` keeps only the "self and nW tokens back"
blocks of `Ops.seq2col`'s symmetric output (block layout confirmed empirically: row i holds
`concat(X[i-nW], ..., X[i], ..., X[i+nW])`, each block width-many columns) -- i.e. it slices off the
leading `(nW+1)*width` columns and discards the rest, so `Maxout` only ever mixes backward context.
Backprop zero-pads the dropped (forward) blocks back to the symmetric width before calling
`Ops.backprop_seq2col`, which is exactly equivalent to having never produced them: seq2col's backward
is a pure scatter-add, so a zero gradient into the forward blocks sends zero gradient to the future
tokens that fed them. Verified against `Ops.seq2col`/`backprop_seq2col` directly (a unit gradient
into row i's self-block routes to X[i] alone) before trusting it in training.

`with_array(..., pad=window_size*depth)` is untouched and still correct here: `Ops.flatten` inserts
`pad` zero rows BEFORE every sequence in the batch (and `pad` more after the last one), so as long as
`pad >= window_size*depth` no sequence's causal window can ever reach into a NEIGHBOURING sequence's
real tokens -- it only ever sees zeros for "before the start of this sentence", same contract the
symmetric encoder already relied on for "before/after this sentence".

WHAT THIS DOES NOT CHANGE. The transition parser still builds every token's tok2vec vector in one
upfront batched forward pass over the whole sentence, and `spacy.TransitionBasedParser.v2`'s own
state features still look at the buffer's next two tokens (B0, B1), whose (now-causal) vectors are
already sitting there waiting -- so this is "the encoder cannot look forwards", not "the parser
processes one word at a time with no lookahead". That is the literal ask; a genuinely token-by-token
streaming parser is a different, larger change (transition-system lookahead, not just the encoder).

Config usage (drops into `spacy.Tok2Vec.v2`'s `encode` slot, same keys as `spacy.MaxoutWindowEncoder.v2`):

    [components.tok2vec.model.encode]
    @architectures = "sud.CausalMaxoutWindowEncoder.v1"
    width = 96
    window_size = 1
    maxout_pieces = 3
    depth = 4
"""
from typing import Callable, List, Tuple, cast

from spacy.util import registry
from thinc.api import Maxout, Model, chain, clone, residual, with_array
from thinc.types import Floats2d, Ragged


def causal_expand_window(window_size: int = 1) -> Model[Floats2d, Floats2d]:
    """Like `thinc.layers.expand_window`, but the output for position i concatenates only
    `X[i-window_size], ..., X[i]` -- no token after i ever contributes. Same calling convention
    (a window-expansion step feeding a Maxout), so it drops straight into the same recipe.
    """
    return Model("causal_expand_window", _causal_expand_forward, attrs={"window_size": window_size})


def _causal_expand_forward(
    model: Model, X, is_train: bool
) -> Tuple[object, Callable]:
    if isinstance(X, Ragged):
        return _causal_expand_ragged(model, X)
    return _causal_expand_floats(model, X)


def _causal_expand_floats(model: Model, X: Floats2d) -> Tuple[Floats2d, Callable]:
    nW: int = model.attrs["window_size"]
    width = X.shape[1] if len(X) else 0
    if len(X) == 0:
        return model.ops.alloc2f(0, width * (nW + 1)), lambda dY: X

    full = model.ops.seq2col(X, nW)  # row i: [X[i-nW..i..i+nW]], (2nW+1)*width columns
    keep = (nW + 1) * width
    # ascontiguousarray: the slice view isn't C-contiguous, and AppleOps' gemm (Maxout) refuses one.
    Y = model.ops.xp.ascontiguousarray(full[:, :keep])  # row i: [X[i-nW..i]], forward blocks dropped

    def backprop(dY: Floats2d) -> Floats2d:
        pad = model.ops.alloc2f(dY.shape[0], full.shape[1] - keep)
        dY_full = model.ops.xp.concatenate([dY, pad], axis=1)
        return model.ops.backprop_seq2col(dY_full, nW)

    return cast(Floats2d, Y), backprop


def _causal_expand_ragged(model: Model, Xr: Ragged) -> Tuple[Ragged, Callable]:
    nW: int = model.attrs["window_size"]
    data = cast(Floats2d, Xr.data)
    width = data.shape[1] if len(data) else 0
    if len(data) == 0:
        empty = model.ops.alloc2f(0, width * (nW + 1))
        return Ragged(empty, Xr.lengths), lambda dYr: Xr

    full = model.ops.seq2col(data, nW, lengths=Xr.lengths)
    keep = (nW + 1) * width
    Y = Ragged(model.ops.xp.ascontiguousarray(full[:, :keep]), Xr.lengths)

    def backprop(dYr: Ragged) -> Ragged:
        pad = model.ops.alloc2f(dYr.dataXd.shape[0], full.shape[1] - keep)
        dY_full = model.ops.xp.concatenate([dYr.dataXd, pad], axis=1)
        dX = model.ops.backprop_seq2col(dY_full, nW, lengths=Xr.lengths)
        return Ragged(dX, Xr.lengths)

    return Y, backprop


@registry.architectures("sud.CausalMaxoutWindowEncoder.v1")
def CausalMaxoutWindowEncoder(
    width: int, window_size: int, maxout_pieces: int, depth: int
) -> Model[List[Floats2d], List[Floats2d]]:
    """`spacy.MaxoutWindowEncoder.v2`, with `causal_expand_window` in place of `expand_window` --
    same width/window_size/maxout_pieces/depth semantics, but no layer ever reads a future token.
    """
    cnn = chain(
        causal_expand_window(window_size=window_size),
        Maxout(
            nO=width,
            nI=width * (window_size + 1),
            nP=maxout_pieces,
            dropout=0.0,
            normalize=True,
        ),
    )
    model = clone(residual(cnn), depth)
    model.set_dim("nO", width)
    # Same bound as the symmetric encoder: enough zero rows that a sentence's causal window can
    # never reach into its neighbour's real tokens in the batched-and-flattened array with_array
    # builds. (The symmetric encoder needs this on both sides; here only the left side is load-
    # bearing, but `with_array`'s `pad` is applied symmetrically and the unused right-hand padding
    # is harmless.)
    receptive_field = window_size * depth
    return with_array(model, pad=receptive_field)
