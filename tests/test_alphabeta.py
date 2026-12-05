import random
from collections import Counter
from collections.abc import Callable, Hashable, Iterator
from dataclasses import dataclass, field, replace
from typing import ClassVar, Self

import pytest

from star_realms_bot.search.alphabeta import Table, alphabeta


@dataclass
class Pile:
    """One pile of Nim: a move takes 1 to 3 stones, and whoever takes the
    last one wins. A finished game scores the winner's `20 - len(moves)`
    (positive for the maximiser), so a sooner win is worth more; a pile still
    in play scores 1 for whoever wins it with best play, the side to move
    winning unless the pile is a multiple of 4.
    """

    stones: int
    maximising: bool = True
    moves: list[int] = field(default_factory=list)
    bound: int | None = None
    """The score of a `minimum()` / `maximum()` sentinel."""

    def __gt__(self, other: Self) -> bool:
        return self.score() > other.score()

    def __lt__(self, other: Self) -> bool:
        return self.score() < other.score()

    def __ge__(self, other: Self) -> bool:
        return self.score() >= other.score()

    def __le__(self, other: Self) -> bool:
        return self.score() <= other.score()

    def score(self) -> int:
        if self.bound is not None:
            return self.bound
        mover_wins = self.stones % 4 != 0
        sign = 1 if mover_wins == self.maximising else -1
        return sign * (20 - len(self.moves)) if self.is_terminal() else sign

    def is_terminal(self) -> bool:
        return self.stones == 0

    def take(self, n: int) -> Self:
        return replace(
            self,
            stones=self.stones - n,
            maximising=not self.maximising,
            moves=[*self.moves, n],
        )

    def children(self) -> Iterator[Self]:
        for n in range(1, min(3, self.stones) + 1):
            yield self.take(n)

    def is_maximising(self) -> bool:
        return self.maximising

    def minimum(self) -> Self:
        return replace(self, bound=-1000)

    def maximum(self) -> Self:
        return replace(self, bound=1000)


class ChildlessPile(Pile):
    """A pile that is not terminal but has no moves to make."""

    def is_terminal(self) -> bool:
        return False

    def children(self) -> Iterator[Self]:
        yield from ()


def test_childless_node_is_treated_as_a_leaf() -> None:
    b = ChildlessPile(5)

    result = alphabeta(b, b.minimum(), b.maximum())

    assert result is b


class ShallowPile(Pile):
    """A pile whose children are childless, so the tree is one move deep:
    once a move is made, the pile is not terminal but has no moves to make."""

    def is_terminal(self) -> bool:
        return super().is_terminal() if not self.moves else False

    def children(self) -> Iterator[Self]:
        if not self.moves:
            yield from super().children()


def test_childless_children_are_scored_as_leaves() -> None:
    """The childless children are not terminal, so each is scored as a pile
    still in play: only taking 1 leaves the opponent a multiple of 4."""
    b = ShallowPile(5)

    result = alphabeta(b, b.minimum(), b.maximum())

    assert result.moves == [1]
    assert result.score() == 1


def minimax(node: Pile) -> int:
    """Brute-force minimax value, for checking alphabeta against."""
    if node.is_terminal():
        return node.score()
    values = [minimax(child) for child in node.children()]
    return max(values) if node.is_maximising() else min(values)


def pile_key(node: Pile) -> Hashable:
    """A Nim position, and the number of moves made, which `score()` reads."""
    return node.stones, node.maximising, len(node.moves)


@pytest.mark.parametrize("key", [None, pile_key])
@pytest.mark.parametrize("to_the_end", [False, True])
@pytest.mark.parametrize("prune_on_ties", [True, False])
@pytest.mark.parametrize("maximising", [True, False])
@pytest.mark.parametrize("stones", range(1, 11))
def test_nim_agrees_with_brute_force_minimax(
    stones: int,
    maximising: bool,
    prune_on_ties: bool,
    to_the_end: bool,
    key: Callable[[Pile], Hashable] | None,
) -> None:
    """With no limit, or one as deep as the longest game, the search is
    exact, with or without a transposition table."""
    b = Pile(stones, maximising)

    result = alphabeta(
        b,
        b.minimum(),
        b.maximum(),
        prune_on_ties=prune_on_ties,
        depth=stones if to_the_end else None,
        key=key,
    )

    assert result.score() == minimax(b)
    assert minimax(b.take(result.moves[0])) == minimax(b)


@pytest.mark.parametrize("prune_on_ties", [True, False])
@pytest.mark.parametrize(
    ("stones", "maximising", "score", "moves"),
    [
        (5, True, 17, [1, 1, 3]),
        (7, False, -17, [3, 1, 3]),
        (8, True, -16, [1, 3, 1, 3]),
        (10, True, 15, [2, 1, 3, 1, 3]),
    ],
)
def test_nim_best_line_is_pinned(
    stones: int,
    maximising: bool,
    score: int,
    moves: list[int],
    prune_on_ties: bool,
) -> None:
    b = Pile(stones, maximising)

    result = alphabeta(b, b.minimum(), b.maximum(), prune_on_ties=prune_on_ties)

    assert result.score() == score
    assert result.moves == moves


def test_result_keeps_the_concrete_node_type() -> None:
    """Pile-only attributes on the result type-check (ty runs over tests)."""
    b = Pile(6)

    result = alphabeta(b, b.minimum(), b.maximum())

    assert result.stones == 0
    assert result.take(0).moves == [*result.moves, 0]


class UnscorablePile(Pile):
    """A bound that fails if anything asks for its score."""

    def score(self) -> int:
        raise AssertionError("bound was scored")


def test_terminal_node_does_not_score_the_bounds() -> None:
    """Returning a leaf needs no comparison, so the bounds go unscored."""
    b = Pile(0, False, [3])
    a = UnscorablePile(0)
    z = UnscorablePile(0, False)

    assert alphabeta(b, a, z) is b


@pytest.mark.parametrize("depth", [0, 1, 2, 3])
def test_depth_limit_stops_the_search_that_many_plies_down(depth: int) -> None:
    b = Pile(10, moves=[1, 1])

    result = alphabeta(b, b.minimum(), b.maximum(), depth=depth)

    assert len(result.moves) <= len(b.moves) + depth


def test_depth_limit_scores_the_frontier_with_score() -> None:
    """At the limit, `score()` is the evaluation: one ply picks the best child."""
    b = Pile(6)

    result = alphabeta(b, b.minimum(), b.maximum(), depth=1)

    assert len(result.moves) == 1
    assert not result.is_terminal()
    assert result.score() == max(child.score() for child in b.children())
    assert result.moves == [2]


def test_depth_zero_returns_the_node_itself() -> None:
    b = Pile(6)

    assert alphabeta(b, b.minimum(), b.maximum(), depth=0) is b


@dataclass
class Tree:
    """A hand-built game tree node, with a `cost` for `ply_cost` to read.

    `value` is the node's score: the true value of a leaf, or the heuristic
    evaluation of an inner node when the search stops there.
    """

    name: str
    value: int
    kids: tuple[Self, ...] = ()
    maximising: bool = True
    cost: int = 1
    moves: list[str] = field(default_factory=list)

    def __gt__(self, other: Self) -> bool:
        return self.value > other.value

    def __lt__(self, other: Self) -> bool:
        return self.value < other.value

    def __ge__(self, other: Self) -> bool:
        return self.value >= other.value

    def __le__(self, other: Self) -> bool:
        return self.value <= other.value

    def score(self) -> int:
        return self.value

    def is_terminal(self) -> bool:
        return not self.kids

    def children(self) -> Iterator[Self]:
        for kid in self.kids:
            yield replace(kid, moves=[*self.moves, kid.name])

    def is_maximising(self) -> bool:
        return self.maximising

    def minimum(self) -> Self:
        return replace(self, name="min", value=-1000, kids=())

    def maximum(self) -> Self:
        return replace(self, name="max", value=1000, kids=())


def cost(node: Tree) -> int:
    return node.cost


def test_free_plies_do_not_use_up_the_depth_budget() -> None:
    """`a` costs nothing, so a one-ply search looks through it to its replies."""
    root = Tree(
        "root",
        0,
        kids=(
            Tree(
                "a",
                100,
                maximising=False,
                cost=0,
                kids=(Tree("a1", 3), Tree("a2", 5)),
            ),
            Tree("b", 4, maximising=False, kids=(Tree("b1", -9),)),
        ),
    )

    result = alphabeta(root, root.minimum(), root.maximum(), depth=1, ply_cost=cost)

    assert result.moves == ["b"]
    assert result.score() == 4


def chain(*costs: int) -> Tree:
    """A line of single moves, `n0` to `nk`, where `nk` costs `costs[k - 1]`.

    Each node's heuristic value is its index, and the last one is terminal.
    """
    node = Tree(f"n{len(costs)}", len(costs), cost=costs[-1])
    for i in reversed(range(1, len(costs))):
        node = Tree(f"n{i}", i, kids=(node,), cost=costs[i - 1])
    return Tree("n0", 0, kids=(node,))


@pytest.mark.parametrize(
    ("costs", "depth", "stop"),
    [
        ((0, 0, 1, 0, 1, 1), 1, "n3"),
        ((0, 0, 1, 0, 1, 1), 2, "n5"),
        ((1, 0, 0, 1, 1), 1, "n1"),
        ((2, 1, 1), 1, "n1"),
        ((0, 0, 0), 1, "n3"),
    ],
)
def test_search_stops_at_the_node_that_uses_up_the_budget(
    costs: tuple[int, ...], depth: int, stop: str
) -> None:
    root = chain(*costs)

    result = alphabeta(root, root.minimum(), root.maximum(), depth=depth, ply_cost=cost)

    assert result.name == stop


@pytest.mark.parametrize("costs", [(1, 1, 1), (0, 0, 0), (1, 0, 1), (5, 5, 5)])
def test_no_depth_limit_searches_to_terminal_nodes_whatever_the_cost(
    costs: tuple[int, ...],
) -> None:
    root = chain(*costs)

    result = alphabeta(root, root.minimum(), root.maximum(), ply_cost=cost)

    assert result.is_terminal()
    assert result.name == "n3"


class CountingTree(Tree):
    """A tree that records how often each node's children are generated."""

    expanded: ClassVar[Counter[str]] = Counter()

    def children(self) -> Iterator[Self]:
        CountingTree.expanded[self.name] += 1
        yield from super().children()


def name(node: Tree) -> str:
    return node.name


def diamond() -> CountingTree:
    """One player's turn of two plays, `p` and `q`, in either order: both
    orders reach the same node `pq`, whose replies `r` and `s` end the line."""
    pq = CountingTree("pq", 0, kids=(CountingTree("r", 3), CountingTree("s", 7)))
    p = CountingTree("p", 0, kids=(replace(pq, name="pq"),))
    q = CountingTree("q", 0, kids=(replace(pq, name="pq"),))
    return CountingTree("root", 0, kids=(p, q))


def test_a_transposition_is_searched_once_with_a_key() -> None:
    CountingTree.expanded.clear()
    root = diamond()

    alphabeta(root, root.minimum(), root.maximum(), key=name)

    assert CountingTree.expanded["pq"] == 1


def test_without_a_key_a_transposition_is_searched_again() -> None:
    CountingTree.expanded.clear()
    root = diamond()

    alphabeta(root, root.minimum(), root.maximum(), prune_on_ties=False)

    assert CountingTree.expanded["pq"] == 2


def test_a_transposed_result_keeps_the_path_that_reached_it() -> None:
    """`pq` is first searched under `p`, which the opponent spoils, then reached
    again under `q`: the best line runs through `q`, not `p`."""
    CountingTree.expanded.clear()
    pq = CountingTree("pq", 0, kids=(CountingTree("r", 3), CountingTree("s", 7)))
    p = CountingTree(
        "p", 0, maximising=False, kids=(replace(pq), CountingTree("t", -5))
    )
    q = CountingTree("q", 0, kids=(replace(pq),))
    root = CountingTree("root", 0, kids=(p, q))

    result = alphabeta(root, root.minimum(), root.maximum(), key=name)

    assert CountingTree.expanded["pq"] == 1
    assert result.moves == ["q", "pq", "s"]
    assert result.moves == alphabeta(root, root.minimum(), root.maximum()).moves


def dag(seed: int, layers: int = 6, width: int = 4, fan: int = 3) -> Tree:
    """A random game tree full of transpositions: each layer's nodes pick
    their children from the same few nodes of the next layer, so a node is
    reached by many paths, with different windows and, since some moves are
    free (`cost` 0), different depth budgets. The sides alternate by layer.
    """
    rng = random.Random(seed)
    below: list[Tree] = []
    for layer in reversed(range(1, layers + 1)):
        below = [
            Tree(
                f"{layer}.{i}",
                rng.randint(-20, 20),
                kids=tuple(rng.sample(below, rng.randint(1, fan))) if below else (),
                maximising=layer % 2 == 0,
                cost=rng.randint(0, 1),
            )
            for i in range(width)
        ]
    return Tree("root", 0, kids=tuple(below))


def depth_limited_minimax(node: Tree, depth: int | None) -> int:
    """Brute-force minimax under the same depth budget as `alphabeta`'s."""
    if node.is_terminal() or (depth is not None and depth <= 0):
        return node.score()
    values = [
        depth_limited_minimax(kid, None if depth is None else depth - kid.cost)
        for kid in node.children()
    ]
    return max(values) if node.is_maximising() else min(values)


@pytest.mark.parametrize("depth", [None, 1, 2, 3])
@pytest.mark.parametrize("prune_on_ties", [True, False])
@pytest.mark.parametrize("seed", range(100))
def test_a_keyed_search_agrees_with_brute_force_on_transposing_trees(
    seed: int, prune_on_ties: bool, depth: int | None
) -> None:
    root = dag(seed)

    result = alphabeta(
        root,
        root.minimum(),
        root.maximum(),
        prune_on_ties=prune_on_ties,
        depth=depth,
        ply_cost=cost,
        key=name,
    )

    assert result.score() == depth_limited_minimax(root, depth)
    first = next(kid for kid in root.children() if kid.name == result.moves[0])
    assert depth_limited_minimax(
        first, None if depth is None else depth - first.cost
    ) == (result.score())
    leaf = root
    for move in result.moves:
        leaf = next(kid for kid in leaf.children() if kid.name == move)
    assert leaf.score() == result.score()


def test_a_table_can_be_shared_between_searches() -> None:
    CountingTree.expanded.clear()
    root = diamond()
    table: Table[CountingTree] = {}
    first = alphabeta(root, root.minimum(), root.maximum(), key=name, table=table)

    again = alphabeta(root, root.minimum(), root.maximum(), key=name, table=table)

    assert again.moves == first.moves
    assert CountingTree.expanded["root"] == 1
