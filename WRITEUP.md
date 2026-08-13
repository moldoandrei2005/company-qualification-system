# Company Qualification and Ranking System

## Executive summary

This project implements a hybrid company-qualification system that converts a
natural-language request into explicit logical requirements and ranks company
profiles according to those requirements. The goal is not merely to retrieve
companies whose text resembles the query, but to preserve the user's actual
constraints and requested company role.

The final architecture uses a large language model only once, at query time,
to compile the request into a small qualification graph. Deterministic
constraints such as country, public status, employee count, revenue, founding
year, and explicitly requested business models are evaluated without a neural
model. Definite failures are pruned. Missing values produce `UNKNOWN` rather
than an automatic rejection. The remaining semantic requirements are scored
independently with the pretrained
`cross-encoder/ms-marco-MiniLM-L6-v2` model. The logical graph then combines
the scores and produces a decreasingly ordered list.

This design uses the LLM for the task for which it is most valuable—query
interpretation—without making one LLM call per company. It is more
role-sensitive than embedding similarity and substantially cheaper and more
consistent than the LLM-per-company baseline.

## 1. Problem formulation

A company search query can contain several different kinds of requirements.
For example:

> Private B2B SaaS companies providing HR solutions in Europe with fewer than
> 200 employees.

This request contains:

- deterministic constraints: private, located in Europe, fewer than 200
  employees;
- an explicitly requested business model: B2B SaaS;
- a semantic company role: provides HR software.

Treating the entire query as one similarity string can hide this structure. A
company might receive a high similarity score because its profile repeatedly
mentions “HR” while failing the SaaS requirement. Conversely, rejecting every
company with an unknown employee count would unnecessarily reduce recall.

The system therefore models qualification as a logical graph rather than a
single similarity score.

## 2. Final computation graph

```text
User query
    |
    v
One LLM query-compilation call
    |
    v
Small qualification graph
    |-- hard-filter nodes
    |-- atomic semantic nodes
    `-- explicit ALL / ANY relationships
    |
    v
Load, normalize, and deduplicate company profiles
    |
    v
Evaluate deterministic projection
    |-- definite FAIL  -> prune
    |-- PASS           -> retain
    `-- UNKNOWN        -> retain with uncertainty
    |
    v
MS MARCO MiniLM cross-encoder
(one company-criterion pair per retained company and semantic node)
    |
    v
Query-relative score normalization
    |
    v
Apply graph logic
    |-- ALL -> weakest mandatory child determines the score
    `-- ANY -> strongest valid alternative determines the score
    |
    v
Rank companies by decreasing graph score
    |
    v
JSON results with scores, evidence status, and execution metadata
```

There is no separate binary decision layer in the final system. The requested
deliverable is an ordered list, so the system preserves the ranking rather
than imposing an arbitrary global threshold. A production application could
add a threshold after calibration, but the current cross-encoder scores should
not be interpreted as calibrated probabilities.

## 3. Approach

### 3.1 Data normalization

The dataset contains 477 input profiles and mixes structured objects, strings,
lists, floats, nulls, and occasionally string representations of dictionaries.
The normalization stage converts these records into one stable internal model.

It performs the following operations:

- parses structured addresses and NAICS values even when serialized as text;
- normalizes country codes;
- converts numeric fields such as revenue and employee count;
- normalizes Boolean public status;
- canonicalizes business-model labels such as `Business-to-Business` to
  `B2B`;
- converts primary and secondary NAICS data to a consistent representation;
- preserves the original record for traceability.

This stage makes subsequent filtering deterministic and isolates data-format
problems from ranking logic.

### 3.2 Deduplication

Duplicate profiles waste inference and can cause the same company to occupy
multiple ranking positions. The deduplicator uses strong identifiers such as
normalized website domain and country, followed by normalized company name and
country where appropriate. It merges confident duplicates and records
ambiguous groups instead of silently combining uncertain identities.

For the supplied dataset:

| Measure | Count |
|---|---:|
| Original profiles | 477 |
| Unique profiles | 451 |
| Removed duplicate records | 26 |
| Confidently merged groups | 23 |
| Ambiguous groups retained for inspection | 1 |

Deduplication is performed before semantic inference, so it directly reduces
the number of model pairs.

### 3.3 Query compilation

The query compiler asks an LLM to transform the request into validated JSON.
The LLM does not inspect or evaluate individual companies. Its output may
contain only supported graph nodes:

- `hard_filter` for a predefined field and operator;
- `semantic` for one atomic company requirement;
- `all` when every child is mandatory;
- `any` when at least one child is sufficient.

The hard-filter registry is injected into the prompt. The response is then
parsed with strict Pydantic models, rejects additional fields, and is validated
against the registry. An LLM cannot invent executable fields such as
`fast_growing`, `supplier`, `manufacturer`, or `uses_shopify`; unsupported
requirements must remain semantic.

For example:

```text
Retail companies using AI for demand forecasting

ALL
|-- semantic: The company sells goods directly to end customers.
`-- semantic: The company uses AI in its own operations to forecast demand.
```

Keeping these requirements separate prevents a model from matching an AI
vendor that does not itself operate as a retailer.

### 3.4 Deterministic hard filters

The implemented hard-filter registry includes:

- country and region membership;
- public/private status;
- employee-count comparisons;
- revenue comparisons;
- founding-year comparisons;
- explicitly requested business-model labels;
- NAICS codes only when an explicit code or curated mapping is available.

Each filter returns one of three states:

- `PASS`: available evidence satisfies the constraint;
- `FAIL`: available evidence contradicts the constraint;
- `UNKNOWN`: the required value is missing or cannot be established safely.

This is important for real-world company data. For example, an unknown
employee count does not prove that a company violates “fewer than 200
employees.” Definite failures are removed, while unknown candidates remain
eligible but carry uncertainty into the output.

Hard filters are evaluated through the graph logic before neural inference. A
company is pruned only when its deterministic projection makes the complete
graph impossible to satisfy. This avoids spending cross-encoder computation on
known mismatches.

### 3.5 Atomic semantic ranking

Every retained company is serialized into a role-focused textual profile using
its name, description, offerings, target markets, industry classifications,
business model, location, and available structured facts.

The cross-encoder receives pairs of the form:

```text
(atomic semantic requirement, complete company profile)
```

Unlike an embedding model, a cross-encoder reads the requirement and company
profile together. It can therefore react to directional relations such as:

- supplies packaging **to** cosmetics brands;
- manufactures equipment **used by** food producers;
- operates charging infrastructure rather than manufacturing vehicles;
- uses Shopify rather than selling Shopify consulting.

Raw MS MARCO logits are converted into deterministic query-relative percentile
ranks. These normalized values make candidates comparable within one semantic
criterion, but they are not probabilities and should not be compared as
absolute confidence across unrelated queries.

### 3.6 Logical aggregation

An `ALL` node represents mandatory conjunction. Its weakest child limits the
overall result. An `ANY` node represents valid alternatives and uses its
strongest child. This explicit aggregation prevents a company from receiving a
high overall score by matching one requirement extremely well while ignoring
another mandatory condition.

The final implementation intentionally keeps graphs small—normally one to
three semantic leaves. Every additional semantic leaf increases inference
linearly, so decomposition is used only for genuinely independent conditions.

### 3.7 Website evidence

The current ranking uses the supplied company profiles and does not crawl every
website. Crawling hundreds of sites for every query would add latency, network
failures, parsing complexity, and cost. Each semantic criterion records whether
it is reasonably website-verifiable, which provides a controlled future
fallback.

A production version could fetch official website evidence only for:

- high-ranked candidates with missing decisive evidence;
- candidates near an acceptance boundary;
- subjective or time-sensitive requirements;
- cases where the profile and hard-filter data conflict.

The fetched evidence should be cached by domain and content hash so it is not
downloaded again for every query.

## 4. Why this design

### Compared with an LLM call per company

The LLM is invoked once per query rather than hundreds of times. Company
evaluation uses deterministic code and a local pretrained cross-encoder. This
reduces monetary cost, latency, and run-to-run variability while preserving
semantic interpretation at the query level.

### Compared with embedding similarity

Embeddings are useful for high-recall retrieval but do not reliably distinguish
related entities with different roles. A cosmetics brand and its packaging
supplier may be semantically close even though only one satisfies a packaging
supplier query. The qualification graph makes the required relation explicit,
and the cross-encoder evaluates the query and profile jointly.

### Compared with NLI, GATs, or company knowledge graphs

An NLI model can expose entailment-style evidence but did not provide a clear
ranking advantage in the experiments and introduced larger model downloads and
more complicated score handling. A graph-attention network would require an
appropriate company graph and labelled training objective; a pretrained GAT
cannot automatically understand this task's custom nodes and relations.
Building persistent company knowledge graphs would also move substantial work
offline without eliminating the query-dependent semantic comparison.

The selected system is therefore the smallest architecture that preserves
explicit query logic and role-aware semantic scoring.

## 5. Trade-offs

The system primarily optimizes for a balance of accuracy, explainability, and
cost.

### Intentional choices

- **Recall under missing data:** `UNKNOWN` values are retained rather than
  rejected.
- **Precision from explicit logic:** mandatory semantic conditions are scored
  separately.
- **Low LLM cost:** one query-compilation call, never one call per company.
- **Determinism:** filtering, validation, normalization, graph aggregation, and
  tie-breaking are deterministic.
- **Moderate implementation complexity:** no trained custom classifier, NLI
  ensemble, GAT, or unconditional web crawler.
- **Ranked output instead of forced classification:** avoids claiming that
  uncalibrated scores are probabilities.

### Costs accepted

- A cross-encoder cannot precompute a single reusable company vector because
  it jointly processes each query criterion and profile.
- Atomic decomposition costs approximately
  `retained_companies x semantic_nodes` model pairs.
- Retaining `UNKNOWN` improves recall but allows incomplete candidates into the
  ranking.
- Relative normalization always orders candidates, even when none is a good
  match.
- The quality of the graph depends on the LLM compiler and its prompt.

## 6. Experiments and ablation study

The system was tested on the assignment queries, additional holdout queries,
and a paired 50-query prompt benchmark. The 50-query benchmark used the same
company data, deterministic filtering code, MS MARCO model, and query set for
both variants.

### Prompt variants

- **V1:** preserved semantically independent mandatory requirements as
  separate graph leaves.
- **V3:** used more contrastive, role-aware wording and aggressively combined
  overlapping requirements to reduce model pairs.

### Measured results

#### Efficiency

| Metric | V1 | V3 | Change from V1 to V3 |
|---|---:|---:|---:|
| Total time for 50 queries | 459.01 s | 395.85 s | 63.16 s faster (13.76%) |
| Company-criterion pairs scored | 18,768 | 15,330 | 3,438 fewer pairs (18.32%) |

V3 was faster because it combined more semantic requirements, so the
cross-encoder evaluated fewer company-criterion pairs. However, V3 used fewer
pairs for only 7 of the 50 queries. Most of the computational savings came from
those seven complex queries.

#### How much the rankings changed

These values compare the two rankings directly; they do not belong to V1 or V3
individually.

| Comparison between V1 and V3 | Result | Plain-language meaning |
|---|---:|---|
| Same company ranked first | 31 of 50 queries (62%) | The versions selected different top companies for 19 queries |
| Average shared companies in the Top 10 | 7.18 of 10 (71.8%) | Roughly seven Top-10 companies were shared per query |
| Queries where V3 evaluated fewer pairs | 7 of 50 (14%) | Efficiency gains were concentrated rather than general |

## 7. Error analysis

### 7.1 No true match in the candidate data

For “Logistics service providers in Poland,” deterministic location filtering
left only a few Polish candidates, including an HR software company and an
electric-vehicle charging operator. The semantic model still had to order
them, even though none clearly satisfied the requested role.

**Cause:** ranking is relative and the system has no calibrated “none of the
above” decision.

**Potential improvement:** calibrate a rejection threshold using labelled
queries or include a synthetic non-match anchor during scoring.

### 7.2 Adjacent-role confusion

For “Manufacturers of industrial equipment used in food and beverage
production,” one version ranked food producers themselves. Similarly,
pharmaceutical packaging queries sometimes promoted pharmaceutical companies
instead of packaging suppliers.

**Cause:** MS MARCO rewards strong topical overlap and was not trained
specifically on company-role relations.

**Potential improvement:** fine-tune a small cross-encoder on hard negatives
such as buyer versus supplier, user versus vendor, manufacturer versus
distributor, and operator versus equipment producer.

### 7.3 Combined semantic requirements

When company type and technology usage were merged into one long semantic
statement, the model sometimes matched only the most salient phrase.

**Cause:** a cross-encoder score is not an exact Boolean proof over clauses.

**Mitigation in the final system:** keep independent mandatory conditions in
separate nodes and combine them explicitly with `ALL`.

### 7.4 Hard filters over incomplete categorical labels

Marketplace queries returned zero candidates because the query compiler used
`business_model contains marketplace`, while no profile contained that exact
normalized label.

**Cause:** absence from a categorical list was treated as contradiction even
though the list may be incomplete.

**Potential improvement:** distinguish authoritative fields from incomplete
enrichment fields. Use missing business-model labels as `UNKNOWN`, or use the
label as a retrieval preference rather than a pruning condition unless field
coverage is verified.

### 7.5 Missing data

Employee count, revenue, and founding year are missing for many profiles.
Retaining unknown candidates avoids false negatives, but a company with several
unknown filters can still rank highly based on semantics.

**Potential improvement:** expose data-completeness flags, apply a small
transparent uncertainty penalty, and verify only the highest-impact missing
facts from trusted sources.

### 7.6 Duplicate or ambiguous identities

The dataset contained repeated domains and names, including regional domains
and records with conflicting attributes. Strong matches were merged, while one
ambiguous group was preserved.

**Potential improvement:** use registered-company identifiers and maintain a
field-level provenance model rather than selecting one complete source record.

## 8. Where the system works well

The approach is strongest when:

- the query contains reliable structured constraints;
- the requested role is explicit and described in the company profile;
- one to three independent semantic requirements are sufficient;
- the dataset contains genuine positive candidates;
- false positives come from an adjacent role that can be expressed explicitly;
- the user wants an ordered shortlist rather than a calibrated legal or
  financial decision.

Examples include public-company size filters, country-specific pharmaceutical
companies, B2B payroll SaaS providers, construction contractors with revenue
constraints, payment-infrastructure providers, and EV battery-material
suppliers.

## 9. Where the system fails

The system is weakest when:

- no candidate actually satisfies the request;
- the decisive relation is absent from the profile;
- subjective requirements such as “innovative” or “fast-growing” lack current
  evidence;
- an incomplete enrichment label is used as a strict filter;
- the requested distinction is subtle but all profiles use similar industry
  vocabulary;
- a company has changed its products, size, or public status since the data was
  collected;
- the compiler creates a redundant, overly broad, or overly compressed graph.

## 10. Assumptions

The implementation makes the following assumptions:

1. A company's primary address is a reasonable interpretation of “in” a
   country or region unless the query explicitly refers to operations or sales.
2. Structured Boolean and numeric fields are more reliable than semantic
   inference when present.
3. The supplied description and offerings reasonably represent the company's
   current core business.
4. Explicit `B2B`, `B2C`, and `SaaS` labels may be used when requested, although
   their completeness must be monitored.
5. Relative cross-encoder ranking is useful even though its scores are not
   calibrated probabilities.
6. Most queries can be represented by a small graph without losing important
   intent.
7. A single pretrained English cross-encoder is adequate for the mostly
   English company profiles.

## 11. Robustness to missing data

Missing data is handled explicitly rather than replaced with invented values.
Normalization preserves nulls, hard filters return `UNKNOWN`, and unknown
candidates are retained. This policy prioritizes recall and makes uncertainty
visible in the output.

The approach remains effective when semantic text is available but numeric
fields are missing. It becomes less reliable when the description, offerings,
and industry data are also sparse. In that situation, the correct response is
low evidence—not a confident semantic classification. A production interface
should display which requirements are unverified.

## 12. Scaling to 100,000 or millions of companies

The current cross-encoder stage is appropriate for hundreds of candidates but
should not score every company in a 100,000-company corpus.

A scaled architecture would be:

```text
Offline
|-- normalize and deduplicate profiles
|-- build database indexes for structured fields
|-- compute company embeddings once
`-- cache normalized profiles and website evidence

Online
|-- compile query once
|-- execute hard filters in SQL/search indexes
|-- use ANN embeddings or BM25 for high-recall candidate retrieval
|-- retain perhaps 200-1,000 candidates
|-- apply the atomic cross-encoder only to this shortlist
`-- return top results
```

Additional scaling changes would include:

- vectorized or database-native hard filtering;
- approximate nearest-neighbour retrieval;
- batching on GPU;
- caching by normalized criterion and company-profile hash;
- asynchronous query execution;
- a pair budget based on candidate and semantic-node counts;
- distillation or quantization of the cross-encoder;
- incremental re-indexing only when a profile changes.

This changes semantic complexity from approximately `O(N x C)` expensive
cross-encoder pairs to `O(K x C)`, where `K` is a much smaller retrieved
shortlist and `C` is the number of semantic criteria.

## 13. Confident but incorrect failure modes

The system can produce high relative scores for incorrect companies when:

- every candidate is poor but one is less poor than the others;
- profile text contains the requested terminology in a customer list or target
  market rather than describing the company's own role;
- a consultancy describes client outcomes as if they were its own product;
- a subsidiary and parent company have mixed attributes;
- an outdated profile contradicts current operations;
- query-relative normalization magnifies small differences between weak raw
  scores;
- the query graph omits a mandatory constraint;
- the company description was generated or enriched incorrectly.

These are particularly dangerous because the final number looks precise. The
output must therefore describe scores as ranking signals, not probabilities.

## 14. Production monitoring

I would monitor:

- Precision@5, Precision@10, NDCG@10, and MRR on a labelled query set;
- metrics by query type rather than only a global average;
- hard-filter pass/fail/unknown rates per field;
- queries returning zero candidates or very few candidates;
- raw cross-encoder score distributions before relative normalization;
- number of semantic nodes and model pairs per query;
- latency percentiles and model throughput;
- duplicate rate and merge conflicts;
- field coverage and freshness;
- graph-validation failures and compiler drift;
- frequency of website fallback requests;
- user reformulations, removals, and selections from the result list.

Role-confusion test sets should be maintained explicitly, including cosmetics
brand versus packaging supplier, retailer versus commerce-platform vendor,
manufacturer versus production-equipment supplier, and EV producer versus
battery-material supplier.

## 15. Improvements I would prioritize next

1. **Create a labelled evaluation set.** Human relevance judgements are needed
   to measure actual Precision@K and NDCG rather than relying on qualitative
   inspection.
2. **Calibrate abstention.** Detect when no candidate is sufficiently supported
   instead of always presenting a relative winner.
3. **Improve hard-filter reliability.** Track which categorical fields are
   complete enough to permit definite failure.
4. **Fine-tune the cross-encoder.** Use company-role hard negatives and atomic
   criteria from real queries.
5. **Add high-recall first-stage retrieval.** Necessary for 100,000 or more
   companies.
6. **Selective website verification.** Fetch only official evidence needed to
   resolve important uncertainty and cache it.
7. **Calibrate graph aggregation.** With labelled data, tune softened ALL/ANY
   aggregation instead of assuming strict minimum and maximum are always
   optimal.

## 16. Signals used most heavily

The system relies most heavily on:

1. explicit structured fields used in hard filters;
2. description and core offerings used by the cross-encoder;
3. role-aware wording in atomic semantic criteria;
4. business-model and industry labels;
5. target markets as supporting rather than decisive evidence.

These signals can mislead when structured fields are outdated, descriptions
use marketing language, offerings describe planned rather than commercial
products, target markets are mistaken for company activities, or categorical
labels are incomplete.

## 17. Final assessment

The final system deliberately avoids unnecessary complexity. Its key insight
is that query interpretation and company evaluation should be separated. An
LLM compiles the user's intent once into validated logic; deterministic code
handles reliable facts; and a small pretrained cross-encoder handles only the
remaining semantic comparisons.

The experiments also demonstrate an important negative result: reducing model
pairs by merging independent semantic requirements can make the system faster
while undermining the purpose of the qualification graph. The final design
therefore retains atomic requirements and accepts a modest additional cost on
complex queries.

This architecture does not solve every form of company qualification, and its
scores are not probabilities. However, it provides a practical, scalable path
between two weak extremes: pure similarity search and one expensive LLM call
per company.
