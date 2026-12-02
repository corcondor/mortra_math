# MORTRA-Math: centroid and proof-gap V3 (CPU research prototype)

## Scope and theorem
A concise GF(2) bilinear tensor `T:U×V→W` has centroid
`Z(T)={(A,B,C):T(Au,v)=T(u,Bv)=C T(u,v)}`. These conditions are linear in the entries of A,B,C. Conciseness means zero left/right radical and output span W. The centroid is a commutative algebra: for c,d in Z, the two products on W agree on every T(u,v), because both equal T(c_U u,d_V v). Surjectivity gives commutation on W; the zero radicals imply commutation on U,V. Over GF(2), x↦x²−x is then linear on Z. Its kernel is the Boolean algebra of idempotents. Split the identity using a basis of this kernel; orthogonal primitive idempotents sum to 1. Mixed terms vanish since T(e_U u,f_V v)=e_W f_W T(u,v)=0 for ef=0. Restrict each factor and transport independently certified rank-one decompositions back to the original coordinates. This is an upper bound for general tensors, not an assumption of tensor-rank additivity.

A regular left and right slice recover a unital algebra by principal isotopy. Test the unit and all associativity identities on basis elements. In commutative unital associative algebras the centroid equals the algebra of multiplication operators; each primitive idempotent corresponds to a local factor. For an associative algebra `A` the Alder–Strassen bound is `rank(A)≥2 dim(A)−t`, t the number of maximal two-sided ideals. The code only uses it when local factors are verified commutative or isomorphic to M2(F2). For F2⊕J with J²=0, the exact 2 dim(A)−1 terms follow from `(a+u)(b+v)=ab+av+bu`. M2(F2) uses the verified seven-term Strassen kernel.

For alternating three-dimensional tensors, recover an invertible map B using linear equations T(x,Bx)=0. Find the output map using the three independent alternating products. `exact_alt.cpp` excludes rank≤4 by meet-in-the-middle over the 343 nonzero rank-one tensors (0,1,2-term sums), and finds a 5-term witness. `centroid.py` transports that witness to all verified alternating blocks. No general additivity lower bound is asserted for multiple alternating blocks.

## Benchmark
`benchmark.py`: 3 seeds 20261240–20261242, 2 cases per family/dimension/seed, 7 families, 126 tensors. Independent GL masks on each mode. Baseline is the V2 fixed portfolio: matrix-slice basis search (exact candidate basis set through n=8, sampled 255 plus standard basis for larger n), three recovered quotient views if available, basic/adaptive CRT and six auxiliary-interpolation policies. It is not an exhaustive run of all possible V2 generated programs, nor a state-of-the-art global tensor-rank solver. Nonmonogenic/alternating test cases fail the quotient recognizer, so the full V2 program grammar also falls back to the basis algorithm there. New portfolio never needs family labels or hidden GL maps. Independent bit-packed verifier checks both old and new coefficient tensors. Cost is number of GF(2) bilinear products, not runtime, memory, XOR count, or official competition score.

Phase 1: 6354→4945 terms, 72 globally optimal (proved by the stated theorem and verified certificates). Phase 2 with alternating rank-5 kernel: 6354→4891, 72 improved and 54 unchanged; 0 worse. 54 locally rank-optimal alternating blocks, no global optimality claim for their sums. 488268 scalar coefficients checked per phase. 18 random control tensors have no nontrivial centroid decomposition. 18 monogenic field cases unchanged.

`gap_curriculum.py` adds rigorous slice-subspace rank-sum and Griesmer lower bounds. For a k-dimensional slice subspace, each rank-one term is active on at most 2^(k-1) nonzero inputs. Also the r linear forms induce a binary linear code of length r, dimension k if all nonzero slices have positive rank, and distance at least their minimum rank. Griesmer gives r≥sum_{i=0}^{k-1}ceil(d/2^i). For a recovered irreducible quotient the entire slice space has min rank n. `curriculum.json` identifies 72 solved tasks and 54 open gaps; no GPU is used for the solved cases in the proposed exploration phase. This is a training curriculum/reward prototype, not evidence of model improvement.

## Reproduce
```
python benchmark.py --seed 20261240 --cases 2 --output result_20261240.json
python benchmark.py --seed 20261241 --cases 2 --output result_20261241.json
python benchmark.py --seed 20261242 --cases 2 --output result_20261242.json
g++ -O3 exact_alt.cpp -o /tmp/exact_alt && /tmp/exact_alt
python gap_curriculum.py
```
Python standard library only; C++ compiler optional for the exhaustive rank-5 proof. Existing V2 source modules are preserved. `phase1/` retains the initial results. No LLM training run and no official Halo submission in this package.

## Literature (established mathematical tools, not claimed as new theorems)
- Smoot, Algebra & Number Theory 19 (2025), centroid of 3-tensors, https://msp.org/ant/2025/19-5/ant-v19-n5-p03-p.pdf
- M. Bläser, Lower bounds for the bilinear complexity of associative algebras (2000), https://doi.org/10.1007/PL00001605
- On the Multilinear Complexity of Associative Algebras (STACS 2023), https://doi.org/10.4230/LIPIcs.STACS.2023.12
- Chengu Wang, Automated Lower Bounds for Bilinear Complexity over Finite Fields (2026), https://arxiv.org/abs/2603.07280 ; https://github.com/wcgbg/tensor-rank-lower-bound
