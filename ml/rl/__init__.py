"""
VEXT Brain - Reinforcement Learning Module

Hierarchical policy network for autonomous pentesting, trained via
offline RL on 297K+ production traces and online RL on CTF targets.

Architecture:
  Layer 1:  TechniqueGraphGNN — GraphSAGE on attack path graphs (~200K params, <1ms)
  Layer 2:  StrategistPolicy — Decision Transformer for methodology selection (~5M params, <3ms)
  Layer 3:  OperatorPolicy — Decision Transformer for tool selection (~10M params, <5ms)
  Layer 11: ContrastiveEncoder — SimCLR vuln fingerprinting (52-dim → 64-dim, <0.1ms)
  Layer 12: BayesianFuzzer — GP + EI for intelligent payload selection (pure numpy)
  Layer 15: RetrievalAugmentedPolicy — FAISS retrieval + logit blending (<1ms)

Components (Foundation — Layers 1-3):
- ml.rl.state_encoder: Fixed-dimension state encoding from raw telemetry
- ml.rl.reward_shaper: Reward computation from ETRs + finding_outcomes
- ml.rl.technique_graph_gnn: GraphSAGE model for attack path pattern learning
- ml.rl.strategist_policy: Strategist Decision Transformer (Layer 2)
- ml.rl.operator_policy: Operator Decision Transformer (Layer 3)
- ml.rl.trajectory_builder: Extract (state, action, reward) trajectories from DB
- ml.rl.dt_dataset: Trajectory datasets with RTG computation
- ml.rl.hierarchical_trainer: 4-stage offline training pipeline
- ml.rl.bc_trainer: Behavioral cloning baseline (validates state encoding)
- ml.rl.online_rl_env: Gym-compatible CTF environment wrapper
- ml.rl.online_trainer: PPO-based online training with rollback safety
- ml.rl.curiosity: Random Network Distillation for exploration bonus
- ml.rl.eval_rl: RL evaluation metrics + promotion gates

Components (Phase 0.5 — Layers 11, 12, 15):
- ml.rl.response_features: Shared 52-dim response feature extraction
- ml.rl.contrastive_encoder: SimCLR encoder + NT-Xent training (Layer 11)
- ml.rl.response_dataset: Training data extraction from execution_telemetry
- ml.rl.fingerprint_index: FAISS index for nearest-neighbor vuln lookup
- ml.rl.bayesian_fuzzer: GP surrogate + Expected Improvement acquisition (Layer 12)
- ml.rl.retrieval_policy: RAP fusion with FAISS retrieval + logit blending (Layer 15)
- ml.rl.sequence_encoder: Attack sequence → 128-dim embedding encoder
- ml.rl.faiss_index: FAISS IVF index construction + search wrapper

Components (Phase 1 — 100-Capability Expansion):
- ml.rl.ucb_methodology: UCB1 methodology selection for Strategist (#38)
- ml.rl.mc_dropout: MC Dropout uncertainty estimation (#92)
- ml.rl.isolation_forest: Isolation Forest anomaly detection (#53)
- ml.rl.mi_feature_selection: Mutual information feature ranking (#87)
- ml.rl.mdl_dedup: MDL-based trajectory deduplication (#90)
- ml.rl.autoencoder_anomaly: Autoencoder anomaly detection (#54)
- ml.rl.lof_novelty: LOF novelty scoring (#55)
- ml.rl.ensemble_selection: Adaptive ensemble weighting (#91)
- ml.rl.ts_forecaster: Time-series performance forecasting (#56)
- ml.rl.entropy_bonus: Entropy exploration bonus (#88)
- ml.rl.surprise_metric: Prediction-error surprise (#89)
- ml.rl.calibration: Temperature scaling calibration (#93)
- ml.rl.conformal_prediction: Conformal prediction sets (#94)

Components (Phase 2 — Training & Graph Expansion):
- ml.rl.ppo_trainer: PPO with GAE advantage estimation (#4)
- ml.rl.sac_trainer: Soft Actor-Critic with auto-temperature (#5)
- ml.rl.multi_task_rl: Shared trunk + per-task heads with GradNorm (#7)
- ml.rl.inverse_rl: MaxEntIRL reward learning from expert demos (#8)
- ml.rl.attention_gnn: Graph Attention Network with multi-head attention (#14)
- ml.rl.hetero_gnn: R-GCN heterogeneous GNN for typed nodes/edges (#15)
- ml.rl.dynamic_gnn: Evolving graph with temporal encoding (#16)
- ml.rl.gnn_link_predict: GCN encoder + bilinear link scoring (#17)
- ml.rl.kg_embeddings: TransE + DistMult knowledge graph embeddings (#19)
- ml.rl.graph_pooling: Multi-strategy graph pooling (mean/max/attention/DiffPool) (#20)
- ml.rl.metric_learning: Triplet-loss metric learning with semi-hard mining (#27)
- ml.rl.disentangled_repr: β-VAE disentangled representation learning (#28)
- ml.rl.multi_view: CCA-style multi-view alignment and fusion (#30)
- ml.rl.self_supervised: Masked prediction + contrastive SSL pretraining (#31)
- ml.rl.icm_curiosity: Intrinsic Curiosity Module (forward prediction error) (#35)
- ml.rl.go_explore: First-return-then-explore with cell archive (#36)
- ml.rl.thompson_sampling: Beta-Bernoulli Thompson Sampling with decay (#39)
- ml.rl.change_point: CUSUM change point detection (#57)
- ml.rl.survival_analysis: Cox Proportional Hazards survival model (#58)
- ml.rl.acquisition_funcs: Bayesian optimization acquisitions (EI/PI/UCB/KG/ES) (#59)

Components (Phase 3 — Core Reasoning):
- ml.rl.dqn_variants: Dueling Double DQN with experience replay (#1)
- ml.rl.a2c_trainer: Advantage Actor-Critic with n-step returns (#2)
- ml.rl.td3_trainer: Twin Delayed DDPG for continuous actions (#3)
- ml.rl.options_framework: Option-Critic hierarchical options (#6)
- ml.rl.world_model: Ensemble dynamics model with dream rollouts (#9)
- ml.rl.mcts_planner: Monte Carlo Tree Search with world model (#10)
- ml.rl.distributional_rl: C51 Categorical DQN with risk metrics (#11)
- ml.rl.cql_offline: Conservative Q-Learning for offline RL (#12)
- ml.rl.mappo_multi_agent: Multi-Agent PPO (centralized critic) (#13)
- ml.rl.temporal_graph: Temporal GNN with GRU node updates (#18)
- ml.rl.gnn_explain: GNN explainability (node/edge importance) (#21)
- ml.rl.subgraph_match: WL-hashing subgraph pattern matching (#22)
- ml.rl.vae_repr: VAE state compression and generation (#25)
- ml.rl.prototype_nets: Prototype-based few-shot classification (#29)
- ml.rl.multi_objective: Multi-objective optimization with Pareto front (#60)
- ml.rl.episodic_memory: Long-term episode storage with embedding retrieval (#62)
- ml.rl.working_memory: LSTM working memory for sequential decisions (#63)

Components (Phase 4 — Advanced Systems):
- ml.rl.graph_generation: Autoregressive attack graph synthesis (#23)
- ml.rl.graph_world_model: Graph-structured world model dynamics (#24)
- ml.rl.hash_embeddings: Multi-hash embeddings for high-cardinality features (#32)
- ml.rl.learned_optimizer: LSTM-based learned optimizer (L2L) (#33)
- ml.rl.active_learning: Uncertainty/diversity active sample selection (#40)
- ml.rl.curriculum_learning: Competence-based difficulty progression (#41)
- ml.rl.memory_augmented: Neural Turing Machine external memory (#64)

Components (Phase 5 — Research Frontier):
- ml.rl.meta_learner: MAML few-shot adaptation (#15b)
- ml.rl.rnd_v2: Enhanced RND with observation normalization (#34b)
- ml.rl.self_play: Attacker vs defender self-play with Elo (#82)
- ml.rl.paired_curriculum: PAIRED adversarial environment design (#83)
- ml.rl.defender_model: Learned WAF/IDS simulation (#84)
- ml.rl.difficulty_scheduler: Adaptive difficulty scheduling (#85)
- ml.rl.competence_progress: Per-skill competence tracking (#86)
- ml.rl.belief_encoder: POMDP Bayesian belief tracker (#102)
"""

__version__ = "1.0.0"
