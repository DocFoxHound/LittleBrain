"""
A LittleBrain character: a federated brain with a basal ganglia action loop (brainspec.stage_bg) playing a
game (prototype/games). Each turn:

  1. look:    the picture is shown for `look` steps; the brain's GPi output per action channel is read over the
              last 3 steps. Lower GPi = that action is released (disinhibited) more.
  2. choose:  softmax over the channels' release (temperature = how much neural noise drives exploration).
  3. act:     the efference copy of the chosen action excites its striatal channel for `act` steps, the game
              answers, and dopamine (reward minus expected reward) arrives while the eligibility traces are hot.
  4. rest:    a short blank.

Dopamine = reward - expected reward. critic="average": one running average of reward. critic="cortex": the
expectation is read out of the cortical activity during the look phase (a linear readout learned by the delta
rule), a stand-in for striosomes / ventral striatum, which learn what each situation is worth (notes/30).
"""

import os

import numpy as np

from backend import to_host, xpof
from brainspec import action_channel



def held_levels(amounts):
    """How much of each item: 0 none, 1 one or two, 2 three or four, 3 five or more (note 134)."""
    a = np.asarray(amounts, float)
    return np.where(a <= 0, 0, np.where(a <= 2, 1, np.where(a <= 4, 2, 3))).astype(int)

def _rules_ctx_names(agent):
    """The action names given to the rule model (note 158), or None."""
    try:
        import rules as _r
        return _r._ctx(agent.rules).get("action_names")
    except Exception:
        return None


class BrainAgent:
    def __init__(self, brain, n_actions, look=20, read=16, act=4, rest=3, temperature=0.02, ach=0.6, seed=0,
                 learn=True, dopamine_gain=1.0, critic="average", critic_lr=0.3):
        self.b, self.n = brain, n_actions
        # 12 with a retina by default (note 125), replacing only the standard 20 (a caller's own look is kept)
        look_env = os.environ.get("LOOK_STEPS", "12" if ("RET.on" in brain.pos and look == 20) else "")
        if look_env:
            # a shorter look (note 120, speed plan 2 phase 1): the action readout settles by step ~10 of 20; the
            # relative timing is kept (value cue 4 steps before the end; the read window skips the first 4 steps)
            look = int(look_env)
            read = look - 4
        self.look, self.act, self.rest, self.read = look, act, rest, read   # read: last steps of the look that count
        self.temperature, self.ach, self.learn, self.dopamine_gain = temperature, ach, learn, dopamine_gain
        self.rng = np.random.default_rng(seed)
        self.timed = getattr(brain.spec, "timed_dopamine", False)
        self.cue_value = 0.0
        self.body_signals = {}
        self.expected = 0.0
        self.critic, self.critic_lr, self.w_value, self.features = critic, critic_lr, None, None
        self.value_groups = ("A.L23", "A.L5IT", "A.L5PT")
        self.chan = {k: action_channel(to_host(brain.tile[k]), n_actions) for k in ("MOT", "GPi", "STR.D1", "STR.D2")}
        P = brain.pos["retina"]
        self._px = P
        # A brain with a retina (vision.py) gets a real eye; older brains sample the picture as before
        self.eye = None
        if "RET.on" in brain.pos:
            from retina import Retina
            self.eye = Retina(brain)
        # Hearing (note 81): sound or text in an observation reaches the ear one frame per brain step
        self.ear, self.hearing = None, None
        if "EAR.sus" in brain.pos:
            from cochlea import Ear
            self.ear = Ear(brain)
        # Knowing where you are (note 83): self-motion reported by the game drives head-direction and grid cells
        self.place = None
        if "MEC.grid" in brain.pos or "ATN.hd" in brain.pos:
            from spatial import SelfMotion
            self.place = SelfMotion(brain)
        # A world model and look-ahead (WORLD_MODEL=1, note 96): learned on the place code, it imagines each action's
        # outcome before the choice and biases the basal ganglia
        self.wm, self.wm_prev, self.wm_phi, self.plan_bonus = None, None, None, None
        self.wm_moving = False   # the world model plans only in worlds where the character moves (note 97)
        self.moves = False       # the character moves (buttons are directions): no per-button baseline (note 133)
        self.wm_abstract = os.environ.get("WM_ABSTRACT", "0") == "1" and self.place is not None
        self.wm_abs, self.active_wm, self.seed_ = None, None, seed
        self.rules, self.rule_facts, self.rule_plan = None, None, None
        if os.environ.get("RULES", "0") == "1":   # rules of action and a plan backward from the goal (note 138)
            from rules import RuleModel
            if getattr(brain, "rules", None) is None or brain.rules.k > n_actions:
                brain.rules = RuleModel(n_actions)
            elif brain.rules.k < n_actions:   # actions added at the end: the rules are kept (note 145)
                brain.rules.k = n_actions
                for name in ("tries", "wins"):
                    arr = getattr(brain.rules, name, None)
                    if arr is not None and len(arr) < n_actions:
                        setattr(brain.rules, name, np.concatenate([arr, np.zeros(n_actions - len(arr), np.float32)]))
            self.rules = brain.rules
        saved = getattr(brain, "planner_abs", None)   # a planner saved with the brain is used again (note 135)
        if saved is not None and saved.k == n_actions:
            self.wm_abs = saved
        if os.environ.get("WORLD_MODEL", "1") == "1" and "MEC.grid" in brain.pos:   # default since note 99
            from world_model import WorldModel
            saved = getattr(brain, "planner_place", None)
            if saved is not None and saved.k == n_actions:
                self.wm = saved
            else:
                self.wm = WorldModel(100, n_actions, seed=seed, n_outcomes=int(os.environ.get("WM_OUTCOMES", "2")))
                brain.planner_place = self.wm
            # strong enough to override the habit (note 96); 20 since TD became the default, which strengthens the habit (note 111)
            self.wm_beta = float(os.environ.get("WM_BETA", "20"))
        # Eye movements (note 76): with a superior colliculus, the eye fixates the centre at the start of each look,
        # and at `saccade_at` steps jumps to where the colliculus points (VISION_SACCADES=0: eye held still)
        self.saccades = self.eye is not None and "SC.deep" in brain.g and os.environ.get("VISION_SACCADES", "1") == "1"   # off in notes 106-112; learned, gaze-aware eye movements by default since note 113
        self.saccade_at, self.gaze_log = 6, []
        # the superficial layer's visual burst is read on the step the picture arrives (note 110)
        self.saccade_from = 0 if os.environ.get("SACCADE_READ", "sup") in ("sup", "priority", "learned") else 1
        self.looked_at = self.attended = None
        # learned gaze (note 111): the basal ganglia gate each collicular burst, look there or hold the gaze, and learn
        # from dopamine which pays in this situation (caudate -> SNr -> SC; Hikosaka, Takikawa & Kawagoe 2000).
        # Saccades shorter than SACCADE_MIN are not made (no jitter on a centred picture)
        self.saccade_min = float(os.environ.get("SACCADE_MIN", "0.1"))
        sensory = "A,V2,V4,IT,MT,TH,SC,AUD"
        lod = os.environ.get("LOD_FRAC", "0.8" if self.eye is not None else "")   # default with a retina (note 125)
        if lod:
            # level of detail (note 116, speed plan S2d): a region whose incoming activity falls below this fraction of
            # its usual level goes dormant (not updated, rates held) until its input returns
            brain.lod_frac = float(lod)
            regions = os.environ.get("LOD_REGIONS", sensory if self.eye is not None else "")
            if regions:   # only the sensory areas may idle (all regions froze PFC and the hippocampus, note 116)
                brain.lod_regions = set(regions.split(","))
        self.bias_lr, self.bias_prev = float(os.environ.get("ACTION_BIAS_LR", "0.02" if self.eye is not None else "0")), None
        self.gaze_learn = self.saccades and os.environ.get("GAZE_LEARN", "1") == "1"
        self.gaze_lr = float(os.environ.get("GAZE_LR", "0.3"))
        self.gaze_rng = np.random.default_rng(seed + 7919)
        self.gaze_now, self.gaze_prev, self.gaze_choices = None, None, []
        # Credit across steps (plan phase 1, note 80): with TD_GAMMA > 0 the value of each situation is learned by
        # temporal-difference errors, and the dopamine at the next turn's cue (gamma x its value) also credits the
        # previous action. Opt-in; 0 keeps the one-turn behaviour.
        # default on (0.9) for brains with a retina since note 109: games now mark their episode ends; the reference
        # brain (no retina) keeps 0, so its results stay reproducible
        default_td = 0.9 if "RET.on" in brain.pos else 0.0
        self.td_gamma = float(os.environ.get("TD_GAMMA", getattr(brain, "td_gamma", None) or default_td))
        self.td_prev, self.v_now, self.cue_dopamine, self.episode_over = None, 0.0, 0.0, False
        self.da_rest = None   # dopamine's resting level: a slow average of its reading over all steps
        # TD(lambda): earlier turns of an episode keep fading eligibility (gamma*lambda per turn), so a chain's first
        # steps get credit sooner (note 80)
        self.td_lambda = float(os.environ.get("TD_LAMBDA", "0.6"))
        self.td_hist = []     # [sensory trace, motor copy, value code, eligibility] of earlier turns, newest first
        self.episodes = []    # the recent turns in order, for replay in sleep (note 105)
        self.last_info = {}
        self.last = {}
        # Dopamine from the brain's own dopamine cells if it has them (reward goes in through the US input);
        # otherwise the stand-in critic below computes it
        self.own_dopamine = "US" in brain.pos and "VTA.DA" in brain.g
        # Called after every brain step as on_step(phase, info): phase is "look", "act" or "rest". The visualizer
        # uses it to draw (and to pause the brain between steps).
        self.on_step = None
        self.turn = self.turns_played = 0
        self.pending = None
        self.game = self.next_observation = None
        self.sleep_requested = False

    def _tick(self, phase, **info):
        if self.on_step is not None:
            self.on_step(phase, info)

    def _retina(self, image):
        if self.eye is not None:
            from retina import Sight
            return Sight(self.eye, image)
        image = np.asarray(image)
        if image.ndim == 3:   # colour picture, older brain: brightness only
            image = image @ np.array([0.299, 0.587, 0.114], np.float32)
        h, w = image.shape
        ix = np.minimum((self._px[:, 0] * w).astype(int), w - 1)
        iy = np.minimum((self._px[:, 1] * h).astype(int), h - 1)
        return image[iy, ix].astype(np.float32)

    def _wm_step(self, wm, phi, body):
        """One step of the world model (notes 96-100): take in what the body wants or is aiming for, learn from the
        last transition, and look ahead from phi to bias the coming choice."""
        from world_model import HIPPOCAMPAL
        # Valuing outcomes by what the body wants, and holding a goal once it has been cued, is the orbitofrontal /
        # prefrontal part (the brain's PFC group stands in for it): silenced, the planner never takes up wants or goals
        # and keeps its starting values. A goal cued once is held until another arrives (working memory, note 100)
        if "want" in body and len(body["want"]) == wm.n_out and "PFC" not in self.b.ablated:
            want = np.asarray(body["want"], np.float32)
            changed = not np.allclose(want, wm.want)
            wm.want = want
            if changed and not (HIPPOCAMPAL & set(self.b.ablated)):
                # a change of what is wanted sets off a burst of replay through the model (note 97)
                wm.dream(int(os.environ.get("WM_REPLAN", "400")))
        if os.environ.get("PLAN_GOALS", "0") == "1" and hasattr(wm, "set_goal"):
            wm.set_goal(getattr(self.b, "current_goal", None))   # values per goal (note 137)
        if self.wm_prev is not None and self.learn:
            p_, a_, r_, o_ = self.wm_prev
            if p_.shape == phi.shape:
                v_before = wm.value(p_)
                wm.observe(p_, a_, r_, phi, o_)
                if os.environ.get("ATTN_VALUE", "0") == "1":
                    # value-driven attention taught by progress (note 137): what was straight ahead when a step brought
                    # the goal nearer (the planner's value rose) becomes worth looking at for this goal; the reward
                    # alone came at the end of a chain, when what was ahead had nothing to do with it
                    gain = wm.value(phi) - v_before
                    if gain > 0 and getattr(self, "attn_ahead", None) is not None:
                        self._teach_template(self.attn_ahead, gain)
        self.wm_prev, self.wm_phi = None, phi
        if not (HIPPOCAMPAL & set(self.b.ablated)):
            q = wm.q(phi)
            try_ = float(os.environ.get("WM_TRY", "0"))
            if try_ > 0:
                # a pull to try what has not been tried here (note 136): the model takes an untried action to change
                # nothing, so without this an action is never tried where it would work (mining at a trunk);
                # novelty-seeking (dopamine responds to new actions and their outcomes); it steers the choice and is
                # never learned as value
                q = q + try_ * wm.untried(phi)
            # The planner always steers. Tried (note 97): scaling it by how much its values differ, and only once
            # something rewarding was found (WM_GATE=1)
            gate = (not wm.rewarded) and os.environ.get("WM_GATE", "0") == "1"
            bonus = None if (gate or self.wm_beta == 0) else self.wm_beta * (q - q.mean())
            # a planner weight of 0 means no planner input at all, and a non-finite plan is dropped (note 128)
            self.plan_bonus = bonus if (bonus is None or np.all(np.isfinite(bonus))) else None

    def sleep_replay(self, passes=3, gain=0.5, actor=None):
        """Replay the day's episodes in sleep (note 105), each from its end back to its start (reverse replay after
        reward; Foster & Wilson 2006; Ambrose et al. 2016): each step's temporal-difference error, reward + gamma x
        the next situation's value - this one's, teaches the critic and the striatum's action values, so value spreads
        back along a chain offline (the hippocampus-to-striatum replay of rodents; Dyna in machine learning). The
        world model replays its remembered places too."""
        from striatal_projection import critic_learn, critic_value, reinforce
        if not self.episodes:
            return 0
        gamma = self.td_gamma or 0.9
        eps, cur = [], []
        for e in self.episodes:
            cur.append(e)
            if e[4]:
                eps.append(cur)
                cur = []
        if cur:
            eps.append(cur)
        n = 0
        for _ in range(passes):
            for ep in eps:
                for i in range(len(ep) - 1, -1, -1):
                    trace, mot, vt, r, done = ep[i]
                    v_next = 0.0 if (done or i + 1 >= len(ep)) else float(critic_value(self.b, ep[i + 1][2]))
                    delta = float(np.clip(r + gamma * v_next - float(critic_value(self.b, vt)), -1.5, 1.5)) * gain
                    critic_learn(self.b, vt, delta)
                    if actor if actor is not None else os.environ.get("SLEEP_ACTOR", "1") == "1":
                        # replaying into the action values too: the situations' codes overlap, so it strengthened the
                        # step next to the reward and weakened the one before it (note 105); SLEEP_ACTOR=0 replays
                        # into the critic only, and the next day's dopamine teaches the actions
                        reinforce(self.b, trace, mot, delta)
                    n += 1
        for wm in (self.wm, self.wm_abs):
            if wm is not None:
                wm.dream(500)
        return n

    def _input_scale(self, like_):
        """What the striatum's centred input is divided by: its running size (note 77), or each input's own running
        spread (STRIATUM_NORM=feature, note 89)."""
        var = getattr(self.b, "trace_var", None)
        if os.environ.get("STRIATUM_NORM", "size") == "feature" and var is not None and var.shape == like_.shape:
            xp = xpof(like_)
            return xp.sqrt(var + 1e-6) * np.sqrt(float(var.size))
        return getattr(self.b, "trace_scale", None) or 1.0

    def _inputs(self, x, action=None, us=0.0):
        d = self._inputs_seen(x, action, us)
        if self.ear is not None:
            import cochlea
            d.update(self.hearing.channels() if self.hearing is not None else self.ear(np.zeros(cochlea.BANDS, np.float32)))
        if self.place is not None and not ({"MEC", "ATN"} & set(self.b.ablated)):
            d.update(self.place.channels())
        return d

    def _inputs_seen(self, x, action=None, us=0.0):
        if self.eye is not None:
            quiet = getattr(self, "_quiet", None)
            if quiet is None:
                quiet = self._quiet = {k: np.zeros(len(self.b.pos[k]), np.float32) for k in self.b.spec.inputs}
            d = {**quiet, **x.channels(), "MOT": self._mot(action)}
        else:
            d = {"retina": x, "MOT": self._mot(action)}
        if self.own_dopamine:
            d["US"] = np.full(len(self.b.pos["US"]), us, np.float32)
        return d

    def _teach(self, delta):
        """The temporal-difference error as a teaching signal (note 80). The critic computes it and it drives the
        dopamine cells (bursts directly, pauses through the lateral habenula); a negative error teaches only if the
        habenula -> RMTg pathway is intact, so silencing it removes learning about harm (track N1)."""
        delta = float(np.clip(delta, -1.5, 1.5))
        if delta < 0 and ({"LHb", "LHb.proj", "RMTg", "RMTg.GABA"} & set(self.b.ablated)):
            return 0.0
        return delta

    def _rest_update(self):
        d = float(self.b.last_dopamine)
        self.da_rest = d if self.da_rest is None else self.da_rest + 0.01 * (d - self.da_rest)

    def _raw(self, avg, update=False):
        """The striatum's sensory input for the value critic: minus a very slow average (~200 turns, so the part every
        picture shares is removed but a frequent situation keeps its value), at a steady size (note 80)."""
        m = getattr(self.b, "value_mean", None)
        if m is None or m.shape != avg.shape:
            m = avg * 0
        dev = avg - m
        n = float(np.linalg.norm(to_host(dev)))
        size = getattr(self.b, "raw_scale", None)
        if update:
            self.b.value_mean = m + 0.005 * (avg - m)
            size = n if not size else size + 0.05 * (n - size)
            self.b.raw_scale = max(size, 1e-3)
        x = dev / (getattr(self.b, "raw_scale", None) or max(n, 1e-3))
        # sparse code: only the most active features (top 5%), all-or-none, so different situations barely overlap
        # and learning one situation's value doesn't disturb another's (pattern separation, as in the dentate gyrus)
        xs = to_host(x)
        k = max(1, int(0.05 * xs.size))
        code = np.zeros_like(xs)
        code[np.argpartition(-xs, k)[:k]] = 1.0 / np.sqrt(k)
        return code

    def _centred(self, avg):
        """The striatum's sensory input as learning sees it: minus recent turns, at a steady size (notes 74, 77)."""
        m = getattr(self.b, "trace_mean", None)
        size = getattr(self.b, "trace_scale", None) or 1.0
        return (avg - m) / size if m is not None and m.shape == avg.shape else avg

    def _mot(self, action=None):
        m = np.zeros(len(self.chan["MOT"]), np.float32)
        if action is not None:
            m[self.chan["MOT"] == action] = 1.0
        return m

    def _per_channel(self, key):
        r = to_host(self.b.g[key].rate)
        return np.array([r[self.chan[key] == a].mean() for a in range(self.n)])

    def choose(self, image):
        moved = False
        if self.eye is not None:
            self.eye.look_at((0.5, 0.5))   # fixate the centre
            self.looked_at = self.attended = self.attn_feat = self.attn_ahead = None
            if os.environ.get("GAZE_CODE", "0") == "1":
                self._gaze_code(None)
        x, gpi, feats = self._retina(image), [], []
        sensed = []   # vision brains: the striatum's sensory input integrated over the read window (note 74)
        cat_seen = []   # the category cells' input and activity over the read window (note 109)
        td = self.td_gamma > 0 and self.timed and "TH.core" in self.b.g
        cue_at = self.look - 4   # the value signal arrives a few steps before the choice; dopamine is read after it
        cue_da, pre_da = 0.0, 0.0
        # the decision bound stays opt-in (note 116: practised decisions still took ~19.5 of 20 look steps, and moving
        # the critic's moment slowed chain learning: 5-step chain day 8 0.62 vs 1.0 by day 3 without it)
        early = os.environ.get("DECIDE_EARLY", "0") == "1"
        bound = float(os.environ.get("DECIDE_BOUND", "0.5"))
        stop_at = self.look
        for s in range(self.look):
            if s >= stop_at:
                break
            signals = dict(self.body_signals)
            if td and s == cue_at:
                from striatal_projection import activity, critic_value
                feat = self._raw(sum(sensed) / len(sensed), update=True) if sensed else activity(self.b)
                self.value_trace = feat     # the critic learns on exactly the code it predicted from
                self.v_now = critic_value(self.b, feat)
                cv = self.td_gamma * self.v_now
                self.cue_value = self.v_now
                if "LHb.proj" in self.b.g and any(p.id == "aversive value -> LHb" for p in self.b.spec.pooled):
                    # better than nothing excites dopamine cells; worse inhibits them through the habenula (N1)
                    signals["value_change"], signals["value_loss"] = max(cv, 0.0), max(-cv, 0.0)
                else:
                    signals["value_change"] = cv
                if self.learn and self.td_prev is not None:
                    prev_mot = self.td_prev[1]
                    tiles = to_host(self.b.tile["MOT"])
                    signals["credit_motor"] = (np.bincount(tiles, weights=prev_mot, minlength=64)
                                               / np.maximum(np.bincount(tiles, minlength=64), 1)).astype(np.float32)
            elif self.timed and not td and s == self.look - 1:
                rates = self.b.g
                value = (float(to_host(rates["STR.SO"].rate).mean())
                         + 4 * float(to_host(rates["BLA.pos"].rate - rates["BLA.neg"].rate).mean()))
                if "TH.core" in rates:
                    # Sample the BLA projection ensembles before their unconditioned
                    # input arrives. Striosomes supply a smaller positive expectation.
                    appetitive = rates["BLA.pos"].rate.reshape(64, -1)[:, 0].mean()
                    aversive = rates["BLA.neg"].rate.reshape(64, -1)[:, 0].mean()
                    value = float(to_host(appetitive - aversive + .15 * rates["STR.SO"].rate.mean()))
                self.cue_value = float(np.clip(value, -1, 1))
                signals["value_change"] = self.cue_value
            self.b.step(self._inputs(x), learn=self.learn, ach=self.ach, signals=signals)
            if td and s >= cue_at:
                cue_da += self.b.last_dopamine - self.da_rest   # against dopamine's resting level
            self._rest_update()
            if self.saccades and s >= self.saccade_from and not moved and s <= self.saccade_at:
                from vision import saccade_target
                target = saccade_target(self.b, self.eye)
                if target is not None:   # the colliculus bursts: look there (once per look)
                    # attention goes there whether or not the eye follows (covert attention, note 131)
                    self.attended = (float(target[0]), float(target[1]))
                    self.attended_match = float(getattr(self.eye, "attn_match", 0.0))
                    self._gaze_code(self.attended[0])
                    ch_ = getattr(self.eye, "attn_choice", None)   # the attended place's features, kept now: later
                    self.attn_feat = None if ch_ is None else (ch_[0].copy(), ch_[1].copy())   # blank frames reset it
                    ah_ = getattr(self.eye, "attn_ahead", None)
                    self.attn_ahead = None if ah_ is None else (ah_[0].copy(), ah_[1].copy())
                    amp = float(np.linalg.norm(np.asarray(target) - self.eye.gaze))
                    go = amp >= self.saccade_min
                    if go and self.gaze_learn:
                        go = self._gaze_gate(target)
                    if go:
                        self.eye.look_at(target)
                        self.looked_at = (float(target[0]), float(target[1]))
                    moved = True
                if moved or s == self.saccade_at:
                    self.gaze_log.append(tuple(self.eye.gaze))
            self._tick("look", image=image, step=s, gaze=tuple(self.eye.gaze) if self.eye is not None else None)
            if s >= self.look - self.read:
                gpi.append(self._per_channel("GPi"))
                if early and stop_at == self.look and s + 1 < cue_at and len(gpi) >= 2:
                    # Deliberation ends once one option is clearly ahead (a decision bound, as in drift-diffusion
                    # accounts of choice): practised choices, where the plan is clear, take fewer brain steps
                    # (note 102). The critic's moment and the dopamine read window move up with it
                    now = -np.mean(gpi, 0) + (self.plan_bonus if self.plan_bonus is not None
                                              and len(self.plan_bonus) == len(gpi[0]) else 0.0)
                    top = np.sort(now)
                    if top[-1] - top[-2] > bound:
                        cue_at, stop_at = s + 1, s + 5
                feats.append(np.concatenate([to_host(self.b.g[k].rate) for k in self.value_groups]))
                if self.eye is not None and "TH.core" in self.b.g:
                    from striatal_projection import activity
                    sensed.append(activity(self.b))
                    if getattr(self.b, "_cat_last", None) is not None:
                        cat_seen.append(self.b._cat_last)
                    # the striatum's drive for this choice is the same integrated, centred input learning uses
                    m = getattr(self.b, "trace_mean", None)
                    avg = sum(sensed) / len(sensed)
                    size = self._input_scale(avg)
                    self.b.cue_online = (avg - m) / size if m is not None and m.shape == avg.shape else None
        if "TH.core" in self.b.g:
            from striatal_projection import activity
            # Eligibility traces integrate presynaptic activity over about a second; a single step of cortical
            # activity is too noisy (vision brains only, so older results stay reproducible)
            self.sensory_trace = sum(sensed) / len(sensed) if sensed else activity(self.b)
            self.raw_trace = self.sensory_trace   # before centring (the world model's abstract state is made from this)
            if sensed and self.wm_abstract and not self.wm_moving and not getattr(self, "wm_done", False):
                # a world model on what is seen (WM_ABSTRACT=1, note 100): the hippocampus maps abstract task spaces as
                # well as places; the state is the sparse, pattern-separated code of the striatum's visual input
                body = getattr(self, "wm_body", {})
                if "holding" in body and os.environ.get("WM_BODY", "1") == "1":
                    # ...or, when the body senses what it carries (note 101), a conjunctive code of that: one pattern
                    # per combination of items held (pattern separation of a clean, low-dimensional sense)
                    phi = self._held_phi(body)
                else:
                    phi = self._raw(self.sensory_trace, update=not td)
                if self.wm_abs is None or self.wm_abs.n != phi.size:
                    self.wm_abs = self._new_abstract_planner(phi.size)
                    self.b.planner_abs = self.wm_abs
                self.active_wm = self.wm_abs
                self._wm_step(self.wm_abs, phi, getattr(self, "wm_body", {}))
            self.b.cue_online = None
            if sensed:
                # What is different about this picture from the pictures usually seen: subtract a running average of
                # recent turns' inputs (habituation at the trial timescale). Without it, "a picture is on" (shared by
                # every picture) dominated learning and colour was never learned (note 74).
                m = getattr(self.b, "trace_mean", None)
                tr = self.sensory_trace
                m = tr * 0 if m is None or m.shape != tr.shape else m
                # ...rescaled to a steady typical size (a slow running average of its size): after centring the
                # input was ~0.1 in size, so its learned drive was too weak to steer the choice (note 77)
                dev = tr - m
                size = getattr(self.b, "trace_scale", None)
                n = float(np.linalg.norm(to_host(dev)))
                size = n if not size else size + 0.05 * (n - size)
                self.b.trace_scale = max(size, 1e-3)
                if os.environ.get("STRIATUM_NORM", "size") == "feature":
                    # each input by its own running spread (note 89): an informative but quiet input counts as much as
                    # a loud one, as input-specific gain control would make it; the whole vector keeps size ~1
                    var = getattr(self.b, "trace_var", None)
                    var = dev * dev if var is None or var.shape != dev.shape else var + 0.02 * (dev * dev - var)
                    self.b.trace_var = var
                self.sensory_trace = dev / self._input_scale(dev)
                # TRACE_MEAN_RATE (note 112): how fast that average follows; at 0.05 (~20 turns) a brain stuck between
                # two pictures sees them as opposites, so one button cannot be right for both
                self.b.trace_mean = m + float(os.environ.get("TRACE_MEAN_RATE", "0")) * (tr - m)
                if not td:
                    self.value_trace = None
            if td and self.learn and self.td_prev is not None:
                # gamma x the value of where the last action led completes the previous turn's temporal-difference
                # error (its outcome part was applied at its outcome): credit the previous action and situation
                from striatal_projection import critic_learn, reinforce
                delta = self._teach(self.td_gamma * self.v_now)
                for tr_, mot_, vt_, e_ in self.td_hist:       # the previous turn (eligibility 1) and fading earlier ones
                    reinforce(self.b, tr_, mot_, delta * e_)
                    critic_learn(self.b, vt_, delta * e_)
                self._gaze_teach(self.gaze_prev, self.td_gamma * self.v_now if isinstance(self.gaze_prev, tuple) else delta)
                if (self.bias_lr > 0 and not self.wm_moving and not self.moves and self.bias_prev is not None
                        and getattr(self.b, "action_bias", None) is not None):
                    self.b.action_bias[self.bias_prev] += self.bias_lr * delta
            self.cue_dopamine = cue_da
            self.timing_trace = None
            if hasattr(self.b, "parallel_fiber_ltd"):
                from association import timing_activity
                self.timing_trace = timing_activity(self.b)
        if cat_seen:   # what the category cells learn from: their look-averaged input and activity (note 109)
            self.b._cat_trial = (sum(c[0] for c in cat_seen) / len(cat_seen), sum(c[1] for c in cat_seen) / len(cat_seen))
        self.features = np.mean(feats, 0)
        self.last_look_steps = min(stop_at, self.look)
        release = -np.mean(gpi, 0)
        if self.plan_bonus is not None and len(self.plan_bonus) == len(release):
            release = release + self.plan_bonus   # the imagined outcomes bias the choice (note 96)
        orient = getattr(self, "orient_actions", None)
        if orient is not None and os.environ.get("ORIENT", "0") == "1" and getattr(self, "attended", None) is not None:
            # the innate orienting reflex (note 132): attention on something that matches what has paid before, off
            # to one side, turns the body that way (the colliculus driving head and body orienting); the learned
            # action values can still override it
            off = self.attended[0] - 0.5
            if abs(off) > float(os.environ.get("ORIENT_MARGIN", "0.12")):
                bonus = float(os.environ.get("ORIENT_GAIN", "0.3")) * getattr(self, "attended_match", 0.0)
                release = release.copy()
                release[orient[0] if off < 0 else orient[1]] += bonus
        if self.bias_lr > 0 and not self.wm_moving and not self.moves:
            # (not when the character moves: there the buttons are directions, and the planner chooses them)
            # each button's learned baseline (note 112): lets one button be right in two situations whose centred
            # inputs are opposites, which a readout of the centred input alone cannot do
            bias = getattr(self.b, "action_bias", None)
            if bias is None or len(bias) != len(release):
                bias = self.b.action_bias = np.zeros(len(release), np.float32)
            release = release + bias
        p = np.exp((release - release.max()) / self.temperature)
        p /= p.sum()
        action = int(self.rng.choice(self.n, p=p))
        self.last = {"release": release, "p": p, "D1": self._per_channel("STR.D1"), "D2": self._per_channel("STR.D2")}
        return action, x

    def outcome(self, x, action, reward):
        self.b.last_reward = float(reward)   # for the striatal territories' trust (note 93)
        if self.critic == "cortex":
            f = self.features
            if self.w_value is None:
                self.w_value = np.zeros_like(f)
            expected = float(self.expected + self.w_value @ f)
            delta = reward - expected
            if self.learn:  # normalized delta rule; the bias term is the running average
                self.w_value += self.critic_lr * delta * f / (f @ f + 1.0)
                self.expected += 0.05 * delta
        else:
            expected = self.expected
            self.expected += 0.05 * (reward - self.expected)
        rpe = float(np.clip(reward - expected, -1, 1)) * self.dopamine_gain
        if self.own_dopamine:
            feedback = self.last_info.get("feedback", True)
            rpe = 0.0
            # credit across steps: the outcome's dopamine is read relative to just before it, over a window that
            # covers the habenula's delayed dip (act steps 2-3 and the first two rest steps), then learned once
            tdw = feedback and self.td_gamma > 0 and self.timed and "TH.core" in self.b.g
            pre_da, out_da = 0.0, 0.0
            for s in range(self.act):
                due = feedback and s == 2
                signals = dict(self.body_signals, outcome_due=due,
                               timing_error=self.last_info.get("timing_error", 0.0) if due else 0.0,
                               value_change=(-self.cue_value if self.timed and due else 0.0))
                if due and self.td_gamma > 0 and self.timed and "TH.core" in self.b.g:
                    # the outcome is measured against the situation's full value (not gamma-discounted)
                    v = self.v_now
                    if (os.environ.get("TD_OUTCOME", "now") == "defer" and not self.episode_over
                            and not bool(self.last_info.get("done", False)) and float(reward) == 0.0):
                        # a step that only leads on (note 112): what it is worth arrives with the next situation, so
                        # no dip now, while the button just pressed is still active (the dip taught the brain's own
                        # synapses to avoid a correct button the next step also needs)
                        v = 0.0
                    if "LHb.proj" in self.b.g and any(p.id == "aversive value -> LHb" for p in self.b.spec.pooled):
                        signals["value_change"], signals["value_loss"] = max(-v, 0.0), max(v, 0.0)
                    else:
                        signals["value_change"] = -v
                if due and "timing_offset" in self.last_info:
                    signals["timing_offset"] = self.last_info["timing_offset"]
                self.b.step(self._inputs(x, action, us=reward if due else 0.0),
                            learn=self.learn, ach=self.ach, arousal=0.3, signals=signals)
                if tdw and s >= 2:
                    out_da += self.b.last_dopamine - self.da_rest
                self._rest_update()
                if due and tdw:
                    pass   # with credit across steps, outcome learning waits for the habenula's delayed dip (below)
                elif due:
                    rpe = self.b.last_dopamine
                    if self.learn and "TH.core" in self.b.g:
                        from striatal_projection import food_outcome, pair_outcome, reinforce
                        if "food_contact" in self.last_info:
                            amount = self.last_info.get("food_reward", 1.) if self.last_info["food_contact"] else 0.
                            food_outcome(self.b, self.sensory_trace, self._mot(action), amount)
                        if "timing_error" in self.last_info:
                            from association import climbing_fiber_credit
                            climbing_fiber_credit(self.b, self.timing_trace, self._mot(action))
                        pair_outcome(self.b, self.sensory_trace, reward)
                        reinforce(self.b, self.sensory_trace, self._mot(action), rpe)
                    if self.learn and self.timed:
                        self.b.record_waking_outcome(rpe)
                self._tick("act", action=action, reward=reward, dopamine=self.b.last_dopamine, step=s)
        else:
            for s in range(self.act):
                self.b.step(self._inputs(x, action), learn=self.learn, ach=self.ach,
                            dopamine=rpe if (self.learn and s == 2) else 0.0, arousal=0.3)
                self._tick("act", action=action, reward=reward, dopamine=rpe if s == 2 else 0.0, step=s)
        for s in range(self.rest):
            self.b.step(self._inputs(0 * x), ach=self.ach)
            if self.own_dopamine and tdw and s < 2:
                out_da += self.b.last_dopamine - self.da_rest
            self._rest_update()
            self._tick("rest", step=s)
        if self.own_dopamine and tdw:
            rpe = self._teach(float(reward) - self.v_now)   # reward minus this situation's value
            if self.learn:
                from striatal_projection import critic_learn, food_outcome, pair_outcome, reinforce
                if "food_contact" in self.last_info:
                    amount = self.last_info.get("food_reward", 1.) if self.last_info["food_contact"] else 0.
                    food_outcome(self.b, self.sensory_trace, self._mot(action), amount)
                if "timing_error" in self.last_info:
                    from association import climbing_fiber_credit
                    climbing_fiber_credit(self.b, self.timing_trace, self._mot(action))
                pair_outcome(self.b, self.sensory_trace, reward)
                reinforce(self.b, self.sensory_trace, self._mot(action), rpe)
                critic_learn(self.b, self.value_trace if getattr(self, "value_trace", None) is not None
                             else self.sensory_trace, rpe)
                for tr_, mot_, vt_, e_ in self.td_hist:       # earlier turns of the episode, fading
                    w = e_ * self.td_gamma * self.td_lambda
                    reinforce(self.b, tr_, mot_, rpe * w)
                    critic_learn(self.b, vt_, rpe * w)
                if self.timed:
                    self.b.record_waking_outcome(rpe)
        return rpe

    def _teach_template(self, ch, signal):
        """Move the attentional template (of the current goal, note 133) toward the features in ch by signal."""
        if not self.learn or ch is None:
            return
        f, mean = ch
        tm = getattr(self.b, "attn_template", None)
        tm = np.zeros(3) if tm is None else np.asarray(tm, float)
        tm = tm + float(os.environ.get("ATTN_LR", "2.0")) * float(signal) * (f - mean)
        nrm = np.linalg.norm(tm)
        self.b.attn_template = (tm * min(1.0, 5.0 / nrm) if nrm > 0 else tm).astype(np.float32)
        goal = getattr(self.b, "current_goal", None)
        if goal is not None:   # one template per goal (note 133)
            if getattr(self.b, "attn_templates", None) is None:
                self.b.attn_templates = {}
            self.b.attn_templates[goal] = self.b.attn_template.copy()

    def _new_abstract_planner(self, n):
        """The planner over what is seen or carried: PLAN_TABULAR=1 keeps only the situations met (note 136)."""
        if os.environ.get("PLAN_TABULAR", "0") == "1":
            from world_model import TabularModel
            return TabularModel(n, self.n, seed=self.seed_)
        from world_model import WorldModel
        return WorldModel(n, self.n, seed=self.seed_, n_outcomes=int(os.environ.get("WM_OUTCOMES", "2")))

    def _held_phi(self, body):
        """The planner's state from what is carried: one pattern per combination (pattern separation of a clean,
        low-dimensional sense; note 101), of present / absent, or with HELD_LEVELS=1 and counts given, of how much
        (none, 1-2, 3-4, 5+; note 134: "enough planks left" can then be told)."""
        if (os.environ.get("PLAN_PARTS", "0") == "1" and "plan_parts" in body
                and os.environ.get("PLAN_TABULAR", "0") == "1" and os.environ.get("PLAN_KEYS", "0") == "1"):
            from world_model import Situation   # the parts themselves as the key (note 137)
            return Situation(int(v_) for v_, n_ in body["plan_parts"])
        if os.environ.get("PLAN_PARTS", "0") == "1" and "plan_parts" in body:
            # the game's summary of the situation as parts, each (value, number of values) (note 135): what is
            # carried and what is around (what is in front within reach, a table nearby), so that what an action
            # does is decided by the state (without them, one state held both success and failure, and failures
            # erased what successes taught)
            idx, size = 0, 1
            for v_, n_ in body["plan_parts"]:
                idx += int(v_) * size
                size *= int(n_)
            phi = np.zeros(size, np.float32)
            phi[idx] = 1.0
            return phi
        if os.environ.get("HELD_LEVELS", "0") == "1" and "amounts" in body:
            lv = held_levels(body["amounts"])
            phi = np.zeros(4 ** len(lv), np.float32)
            phi[int(sum(int(l_) * 4 ** i for i, l_ in enumerate(lv)))] = 1.0
            return phi
        h = [int(v > 0.5) for v in body["holding"]]
        phi = np.zeros(2 ** len(h), np.float32)
        phi[sum(b_ << i for i, b_ in enumerate(h))] = 1.0
        return phi

    def begin_turn(self, obs):
        if self.pending is not None:
            raise ValueError("the previous action still needs its outcome")
        self.turn = self.turns_played
        self.body_signals = {k: float(obs.body[k]) for k in ("thirst", "social_contact") if k in obs.body}
        if "hunger" in obs.body:
            hunger = float(obs.body["hunger"])
            self.body_signals.update(hunger=hunger, satiety=1.0 - hunger)
        frames = getattr(obs, "frames", None)
        if self.place is not None:
            self.place.move(getattr(obs, "motion", None), obs.body)
            if getattr(obs, "motion", None):
                self.moves = True
                if os.environ.get("WM_PLACE", "1") == "1":   # WM_PLACE=0 (note 133): no place-based planner
                    self.wm_moving = True
        if os.environ.get("HELD_CODE", "0") == "1" and "amounts" in obs.body:
            # how much of each thing is carried, as its own striatal territory (note 134): one unit per item and level
            lv = held_levels(obs.body["amounts"])
            code = np.zeros(4 * len(lv), np.float32)
            code[4 * np.arange(len(lv)) + lv] = 1.0
            if os.environ.get("PLAN_PARTS", "0") == "1" and "around" in obs.body:   # what is around (note 135)
                code = np.concatenate([code, np.asarray(obs.body["around"], np.float32)])
            self.b._held_code = code
        if obs.body.get("goal") == "survive" and os.environ.get("DRIVES") == "1" and isinstance(obs.body.get("state"), dict):
            # goals chosen from needs (note 178; backlog C7): a hostile thing within reach, fight it; night and not up
            # out of reach, get up two blocks (pillaring, a learned move); hungry with food, eat; else nothing to do.
            # Innate drives, as hunger was (note 144); what keeps the body safe is what is learned
            s_ = obs.body["state"]
            kinds_ = ("zombie", "skeleton", "creeper", "spider")
            hostile = [k for k in kinds_ if s_.get("front_" + k)]
            seen_h = any(s_.get("seen_" + k) for k in kinds_)
            hp = s_.get("health", 20)
            hurt_now = getattr(self, "_last_hp", hp) > hp and not obs.body.get("from_home")
            self._last_hp = hp
            obs.body = dict(obs.body)
            self.drive_act = None
            if hostile:
                obs.body["goal"], obs.body["goal_amount"] = "rotten_flesh", None
            elif hurt_now and not seen_h:
                # hit by something unseen: turn to face it (an orienting reflex to pain)
                obs.body["goal"], obs.body["goal_amount"] = "none", None
                self.drive_act = "turn right"
            elif (s_.get("night") or seen_h or hurt_now) and not s_.get("perched", s_.get("elevation", 0) >= 2):
                # (two up from where it stands, by pillaring, until perched: no place round it to stand on; note 179)
                obs.body["goal"], obs.body["goal_amount"] = "elevation", s_.get("elevation", 0) + 2
            elif s_.get("night") or s_.get("perched", s_.get("elevation", 0) >= 2):
                # safe up there, or night: stay and keep watch (wandering, it stepped off its pillar)
                obs.body["goal"], obs.body["goal_amount"] = "none", None
                self.drive_act = "turn left a little"
            elif s_.get("hungry") and s_.get("food_carried"):
                obs.body["goal"], obs.body["goal_amount"] = "food_level", None
            elif s_.get("blocks_carried", 0) < 6:
                # daytime: get ready for the night, blocks to climb out of reach (from nothing: a tree, a pickaxe,
                # stone; note 178)
                obs.body["goal"], obs.body["goal_amount"] = "cobblestone", None
            else:
                obs.body["goal"], obs.body["goal_amount"] = "none", None
            self.drive = obs.body["goal"] if self.drive_act is None else self.drive_act
        goal = obs.body.get("goal")
        if goal is not None:   # the current goal, held as the prefrontal cortex holds it (note 133)
            self.b.current_goal = str(goal)
            if os.environ.get("GOAL_CODE", "0") == "1":
                names = getattr(self, "goal_names", None) or [str(goal)]
                code = np.zeros(len(names), np.float32)
                if str(goal) in names:
                    code[names.index(str(goal))] = 1.0
                self.b._goal_code = code
        self.plan_bonus = None
        self.active_wm = None
        if self.wm is not None and self.wm_moving:
            # (in a game where the character never moves, the place never changes: the model would only learn which
            # button pays on average, regardless of the picture, and push toward it; WM_ABSTRACT plans on what is
            # seen instead, in choose)
            self.active_wm = self.wm
            self._wm_step(self.wm, self.place.place_code(), obs.body)
        self.wm_body = obs.body
        self.wm_done = False
        if (self.wm_abstract and not self.wm_moving and "holding" in obs.body
                and os.environ.get("WM_BODY", "1") == "1"):
            # a body sense of what is carried is known before looking (note 101): plan now, so the plan can end
            # deliberation early once it is clear (DECIDE_EARLY)
            phi = self._held_phi(obs.body)
            if self.wm_abs is None or self.wm_abs.n != phi.size:
                self.wm_abs = self._new_abstract_planner(phi.size)
                self.b.planner_abs = self.wm_abs
            self.active_wm = self.wm_abs
            self._wm_step(self.wm_abs, phi, obs.body)
            self.wm_done = True
        if self.rules is not None and isinstance(obs.body.get("state"), dict):
            # the plan's next step, or, with no plan, a pull toward actions little tried (note 138)
            self.rule_facts = dict(obs.body["state"])
            kinds = [k[len("seen_"):] for k in self.rule_facts if k.startswith("seen_")]
            if kinds and os.environ.get("VISION_SEEN") in ("learn", "use"):
                # learned recognition of what is seen ahead (note 149): taught by the clean sense, then standing in
                from seeing import SeenReadout, eye_features
                feat = eye_features(obs.image)
                ro = getattr(self.b, "seen_readout", None)
                if ro is None or (set(ro.kinds) != set(kinds) and not set(ro.kinds) & set(kinds)):
                    ro = self.b.seen_readout = SeenReadout(len(feat), kinds)
                # (a trained readout is kept and used for the kinds it knows: with routes on, the facts also have a
                # furnace, a table and a pig seen, and a fresh untrained readout replaced it, saying 0.5 to everything;
                # note 169)
                kinds = [k for k in kinds if k in ro.kinds]
                pred = ro.predict(feat)
                truth = {k: self.rule_facts["seen_" + k] for k in kinds}
                self.seen_log = getattr(self, "seen_log", [])
                self.seen_log.append({k: (round(pred[k], 2), truth[k]) for k in kinds})
                if os.environ.get("VISION_SEEN") == "learn" and self.learn:
                    ro.learn(feat, truth)
                else:
                    for k in kinds:
                        self.rule_facts["seen_" + k] = int(pred[k] > 0.5)
            sro = getattr(self.b, "sight_readout", None)
            if sro is not None and os.environ.get("VISION_SIGHT") == "patch" and obs.body.get("sight_cells") is not None:
                # attending to each thing in view and recognising it (note 169): what is seen, what is within reach,
                # and where each kind is, from the brain's own recognition of each visible thing (where things stand
                # in view, and how far: a stand-in for depth)
                from seeing import patch_features
                cells, labels = obs.body["sight_cells"], obs.body.get("sight_cell_labels") or []
                if os.environ.get("VISION_SIGHT_LEARN") == "1" and self.learn:
                    # learning in play (note 171): what mining the thing faced within reach gave says what it was (a
                    # stone gives cobblestone, ...): the readout learns from it, with no teacher
                    prev = getattr(self, "_faced_prev", None)
                    names_ = _rules_ctx_names(self)
                    if prev is not None and names_ and getattr(self, "_last_act", None) is not None \
                            and names_[self._last_act] == "mine":
                        before_, feat_, cell_ = prev
                        gave = {"cobblestone": "stone", "coal": "coal_ore", "raw_iron": "iron_ore", "oak_log": "oak_log"}
                        got = [kind for item, kind in gave.items()
                               if self.rule_facts.get(item, 0) > before_.get(item, 0) and kind in sro.kinds]
                        gone = cell_ not in {tuple(int(v) for v in c[0]) for c in cells}
                        # (only if the thing faced is gone now: it is the one that broke; note 171)
                        if len(got) == 1 and gone:
                            sro.learn(feat_, {k: int(k == got[0]) for k in sro.kinds})
                            self.sight_taught = getattr(self, "sight_taught", 0) + 1
                mem = getattr(self, "vis_memory", None)
                if obs.body.get("from_home") or mem is None:
                    mem = self.vis_memory = {}
                seen, near, log, placed = {k: 0 for k in sro.kinds}, {k: 0 for k in sro.kinds}, {}, set()
                votes = getattr(self, "vis_votes", None)
                if votes is None or obs.body.get("from_home"):
                    votes = self.vis_votes = {}
                now_ = []
                self._faced_prev, faced_off = None, None
                for i, (cell, dist, sx, sy, sz) in enumerate(cells):   # nearest first
                    pf_ = patch_features(obs.image, sx, sy, sz)
                    off = abs(sx - 0.5) + abs(sy - 0.5)
                    if dist <= 4.5 and off < 0.25 and (faced_off is None or off < faced_off):
                        # the thing faced within reach, nearest the middle of the view: what a "mine" now would hit
                        faced_off = off
                        self._faced_prev = (dict(self.rule_facts), pf_, tuple(int(v) for v in cell))
                    p_ = sro.predict(pf_)
                    k_best = max(sro.kinds, key=lambda k: p_[k])
                    c_ = tuple(int(v) for v in cell)
                    for k in sro.kinds:
                        log[(i, k)] = (round(p_[k], 2), int(i < len(labels) and labels[i] == k))
                    # what is where, by votes (note 170): a place gains a vote when it is recognised as a kind and loses
                    # one when it is in view and not that kind; one wrong look no longer moves the remembered place
                    # (recognition right 96-98% of looks, but ~8 things a look: a wrong one every few steps)
                    for k in sro.kinds:
                        v_ = votes.setdefault(k, {})
                        if p_[k_best] > 0.5 and k_best == k:
                            v_[c_] = min(5, v_.get(c_, 0) + 1)
                        elif c_ in v_:
                            v_[c_] -= 1
                            if v_[c_] <= 0:
                                del v_[c_]
                    if p_[k_best] > 0.5:
                        seen[k_best] = 1
                        if dist <= 4.5:   # (what is recognised now and within reach: acting needs no votes, note 173)
                            near[k_best] = 1
                            now_.append((dist, c_, k_best))
                # what to act on (note 172): the nearest thing within reach recognised as the kind the goal comes
                # from, else the nearest recognised one; the motor program (mining) acts on it
                want = {"cobblestone": "stone", "coal": "coal_ore", "raw_iron": "iron_ore", "oak_log": "oak_log"}.get(
                    obs.body.get("goal"))
                # (what is recognised now: a block seen for the first time was no target, the first "mine" of every try
                # did nothing, and a brain learning with its own vision never got a log; note 173)
                reach_ = [(d_, c_, k_) for d_, c_, k_ in now_]
                reach_.sort(key=lambda r_: (r_[2] != want, r_[0]))
                self.motor_target = reach_[0][1] if reach_ else None
                here = obs.body.get("space", {}).get("pos") if isinstance(obs.body.get("space"), dict) else None
                yaw = obs.body.get("space", {}).get("yaw") if isinstance(obs.body.get("space"), dict) else None
                if here is not None and yaw is not None:
                    # a place near and in view with nothing there now (mined, or never there): a vote less
                    import math as _m
                    visible = {tuple(int(v) for v in c[0]) for c in cells}
                    fx, fz = -_m.sin(yaw), -_m.cos(yaw)

                    def seen_through(c, d):
                        # something visible beyond the place, at about its bearing and height: the line of sight
                        # passes through it, so it is empty (hidden is not gone: a wall hid the stone's top as the
                        # brain walked up to it, and it was forgotten; note 172)
                        b_ = _m.atan2(c[2] + 0.5 - here[2], c[0] + 0.5 - here[0])
                        for v_ in cells:
                            vc = v_[0]
                            if v_[1] <= d + 0.5 or abs(vc[1] - c[1]) > 1:
                                continue
                            bv = _m.atan2(vc[2] + 0.5 - here[2], vc[0] + 0.5 - here[0])
                            if abs((bv - b_ + _m.pi) % (2 * _m.pi) - _m.pi) < _m.radians(8):
                                return True
                        return False
                    for k in sro.kinds:
                        for c in list(votes.get(k, {})):
                            dx, dz = c[0] + 0.5 - here[0], c[2] + 0.5 - here[2]
                            d = _m.hypot(dx, dz)
                            if 1.0 < d < 6.0 and (dx * fx + dz * fz) / d > _m.cos(_m.radians(22)) and c not in visible \
                                    and seen_through(c, d):
                                votes[k][c] -= 1
                                if votes[k][c] <= 0:
                                    del votes[k][c]
                for k in sro.kinds:
                    good = {c: n for c, n in votes.get(k, {}).items() if n >= 2}
                    if good:
                        top = max(good.values())
                        best = [c for c, n in good.items() if n == top]
                        if here is not None:
                            best.sort(key=lambda c: (c[0] + 0.5 - here[0]) ** 2 + (c[2] + 0.5 - here[2]) ** 2)
                        mem[k] = best[0]
                    elif k in mem and not votes.get(k):
                        del mem[k]
                self.sight_log = getattr(self, "sight_log", [])
                self.sight_log.append(log)
                for k in sro.kinds:
                    self.rule_facts["seen_" + k] = seen[k]
                    self.rule_facts["front_" + k] = near[k]
                    # the routes and remembered directions to these come from the world's clean memory (which saw
                    # through a pit's walls): gone, the spatial planner uses what the brain itself saw (note 169)
                    for side in ("ahead", "left", "right", "behind"):
                        self.rule_facts.pop(f"path_{k}_{side}", None)
                        self.rule_facts.pop(f"mem_{k}_{side}", None)
                if isinstance(obs.body.get("space"), dict):
                    obs.body["space"] = dict(obs.body["space"],
                                             targets={**{k: v for k, v in obs.body["space"]["targets"].items()
                                                         if k not in sro.kinds}, **mem})
            elif sro is not None and os.environ.get("VISION_SIGHT") == "use" and obs.body.get("sight") is not None:
                # recognition by region of the view, with depth (note 169): what is seen ahead, what is within
                # reach, and where things are remembered, from the brain's own vision (depth: a stand-in)
                from seeing import regions_features
                sight, labels = obs.body["sight"], obs.body.get("sight_labels") or [{}, {}, {}]
                mem = getattr(self, "vis_memory", None)
                if obs.body.get("from_home") or mem is None:
                    mem = self.vis_memory = {}
                seen, near, log = {k: 0 for k in sro.kinds}, {k: 0 for k in sro.kinds}, {}
                for reg, feat in enumerate(regions_features(obs.image)):
                    p_ = sro.predict(feat)
                    for k in sro.kinds:
                        log[(reg, k)] = (round(p_[k], 2), int(k in labels[reg]))
                        if p_[k] > 0.5:
                            seen[k] = 1
                            if sight[reg] is not None:
                                cell, dist = sight[reg]
                                mem[k] = tuple(int(v) for v in cell)
                                if dist <= 4.5:
                                    near[k] = 1
                self.sight_log = getattr(self, "sight_log", [])
                self.sight_log.append(log)
                for k in sro.kinds:
                    self.rule_facts["seen_" + k] = seen[k]
                    self.rule_facts["front_" + k] = near[k]
                if isinstance(obs.body.get("space"), dict):
                    # the spatial planner's targets from what the brain itself has seen (the world's memory: clean)
                    obs.body["space"] = dict(obs.body["space"],
                                             targets={**{k: v for k, v in obs.body["space"]["targets"].items()
                                                         if k not in sro.kinds}, **mem})
            gro = getattr(self.b, "ground_readout", None)
            if gro is not None and os.environ.get("VISION_GROUND") == "use":
                # the ground ahead from the brain's own vision (note 151), not the clean sense
                from seeing import view_features
                gpred = gro.predict(view_features(obs.image))
                self.ground_log = getattr(self, "ground_log", [])
                self.ground_log.append({k: (round(gpred[k], 2), self.rule_facts.get(k, 0)) for k in gro.kinds})
                for k in gro.kinds:
                    if k in self.rule_facts:
                        self.rule_facts[k] = int(gpred[k] > 0.5)
            import rules as _rules
            _rules.set_context(self.rules, space=obs.body.get("space"))   # the map of the place (note 158)
            plan = self.rules.plan(self.rule_facts, obs.body.get("goal"), amount=obs.body.get("goal_amount"))
            self.rule_plan = plan
            bonus = float(os.environ.get("RULE_TRY", "0.5")) * self.rules.novelty(self.rule_facts)[:self.n]
            variety = float(os.environ.get("RULE_VARIETY", "0"))
            if variety > 0 and not plan:
                # gathering a variety (note 140): a known action that would bring a kind of thing not at hand pulls
                # harder, so untried crafts are tried with more at hand (random play rarely had planks, sticks and a
                # table near at once)
                have = {k for k, v in self.rule_facts.items() if v > 0}
                for a_ in list(self.rules.succ):
                    if a_ < self.n and self.rules.applicable(self.rule_facts, a_):
                        new = {k for k, d in self.rules.effect(a_).items() if d > 0 and k not in have}
                        bonus[a_] += variety * len(new)
            goal_act = (getattr(self, "goal_actions", None) or {}).get(obs.body.get("goal"))
            for fact, act_ in (getattr(self, "situation_actions", None) or {}).items():
                # instincts tied to a situation (note 150): at a drop with blocks in hand, a pull toward placing one
                # (the owner's "crouch to the edge"); only while exploring, never over a plan
                if not plan and self.rule_facts.get(fact, 0) and act_ < self.n:
                    bonus[act_] += float(os.environ.get("RULE_GOAL_TRY", "0"))
            if not plan and goal_act is not None and goal_act < self.n:
                # no plan for the goal: try the action that makes that very thing (note 142; an untried recipe is
                # then found where its ingredients are at hand)
                bonus[goal_act] += float(os.environ.get("RULE_GOAL_TRY", "0"))
                goal_ = obs.body.get("goal")
                if os.environ.get("RULE_EFFECT") == "common" and not any(
                        c.get(goal_, 0) > 0 for _, c in self.rules.succ.get(goal_act, [])):
                    # (never made the goal: records where something else changed do not count; note 162)
                    # never done yet: try the thing itself first (note 161: crafting an iron axe used up the ingots
                    # and sticks an untried iron pickaxe needed, in a lesson with two tries per recipe)
                    bonus[goal_act] += 2.0
            if obs.body.get("from_home") and os.environ.get("RULE_EFFECT") == "common":
                # a new try starts fresh (note 164): the last try ended with the same plan and facts this one starts
                # with, and the brain began it "frustrated", crafting torches with a good plan to pillar up
                self._plan_fails, self._plan_last, self._plan_hist, self._explore_left = 0, None, [], 0
            # frustration (note 145): the plan's step did nothing twice in a row here: explore instead this time
            scan_ = {int(x) for x in os.environ.get("RULE_SCAN_ACTIONS", "").split(",") if x}
            # (not for turning to look: a scan is meant to repeat with nothing changing until the thing comes into view;
            # frustration there had the brain wander off crafting; note 150)
            same_step = (plan and plan[0] not in scan_
                         and getattr(self, "_plan_last", None) == (plan[0], tuple(sorted(self.rule_facts.items()))))
            self._plan_fails = (getattr(self, "_plan_fails", 0) + 1) if same_step else 0
            self._plan_last = (plan[0], tuple(sorted(self.rule_facts.items()))) if plan else None
            stuck = None
            if plan and self._plan_fails >= int(os.environ.get("RULE_FRUSTRATION", "1000000")):
                stuck = plan
                plan = None
            # frustration with a whole plan (note 150): the same plan proposed again and again without reaching the
            # goal (its first step changing things each time, so the step-wise frustration never came): explore for
            # a couple of steps
            hist = getattr(self, "_plan_hist", [])
            hist = (hist + [tuple(plan) if plan else None])[-8:]
            self._plan_hist = hist
            if (plan and os.environ.get("RULE_PLAN_FRUSTRATION") == "1" and hist.count(tuple(plan)) >= 4
                    and getattr(self, "_explore_left", 0) <= 0
                    and not (os.environ.get("RULE_EFFECT") == "common" and plan[0] in scan_)):
                # (not while looking round: a search repeats the same plan until the thing comes into view, and
                # exploring then had it crafting in the middle of looking for a pig; note 160)
                self._explore_left = 2
                self._plan_hist = []
                self._stuck_plan = plan
            if getattr(self, "_explore_left", 0) > 0:
                self._explore_left -= 1
                stuck = stuck or getattr(self, "_stuck_plan", None)
                plan = None
            if os.environ.get("VISION_SIGHT") == "patch":
                # looked all round and saw nothing (note 169): go somewhere else and look again, a jump forward (out of
                # a pit, onto a step); with sight that walls block, a pit hid the stone the clean sense saw through
                looking = plan and plan[0] in scan_ and not any(v for k, v in self.rule_facts.items()
                                                                if k.startswith("seen_"))
                self._looked = (getattr(self, "_looked", 0) + 1) if looking else 0
                sp_ = obs.body.get("space")
                names_ = _rules_ctx_names(self)
                if obs.body.get("from_home") or not hasattr(self, "_visited"):
                    self._visited, self._explore_to = set(), None
                if isinstance(sp_, dict):
                    self._visited.add((int(sp_["pos"][0] // 1), int(sp_["pos"][2] // 1)))
                if any(v for k, v in self.rule_facts.items() if k.startswith("seen_")):
                    self._explore_to = None
                if self._looked >= 9:
                    # (go somewhere else to look from, as animals explore: a place 4-8 blocks off not visited lately,
                    # walked to by the spatial planner; with walls in the way the stone is seen only from the other
                    # side; note 172; a jump forward when there is no map)
                    self._looked = 0
                    if isinstance(sp_, dict):
                        import space_plan
                        self._explore_to = space_plan.explore_target(sp_, self._visited, self.rng)
                    if self._explore_to is None:
                        plan = [int(os.environ.get("RULE_EXPLORE_MOVE", "3"))] + list(plan[1:])
                if self._explore_to is not None and isinstance(sp_, dict) and names_:
                    import space_plan
                    here_ = (int(sp_["pos"][0] // 1), int(sp_["pos"][2] // 1))
                    steps_ = None if here_ == self._explore_to else space_plan.plan(
                        sp_, ("at", self._explore_to), {"walk": 1.0, "drop": 1.0, "step_up": 1.5})
                    first_ = space_plan.first_action(sp_, steps_) if steps_ else None
                    if first_ in names_:
                        plan = [names_.index(first_)]
                    else:
                        self._explore_to = None
            if stuck and os.environ.get("RULE_EXPLORE_NEEDS") == "1":
                # exploring when stuck (note 157): try other ways to what the stuck plan's steps need, not whatever
                # brings something new (it crafted torches and shovels with the stone on its right)
                wanted = set()
                for s_ in stuck:
                    for k, v in (self.rules.needs(s_) or {}).items():
                        if self.rule_facts.get(k, 0) < v:
                            wanted.add(k)
                pull = np.zeros_like(bonus)
                for k in wanted:
                    for a_ in self.rules._producers(k):
                        if a_ < self.n and a_ != stuck[0]:
                            pull[a_] = float(os.environ.get("RULE_GOAL_TRY", "0.5"))
                if pull.any():
                    bonus = pull
            names_d = _rules_ctx_names(self)
            if getattr(self, "drive_act", None) and names_d and self.drive_act in names_d:
                plan = [names_d.index(self.drive_act)]   # (a drive's own act: stay and watch, turn to a hit; note 178)
            if plan:
                bonus = bonus * 0.0
                bonus[plan[0]] += float(os.environ.get("RULE_GAIN", "2.0"))
            self.plan_bonus = bonus.astype(np.float32)
        self.hearing = None
        if self.ear is not None:
            import cochlea
            sound = getattr(obs, "sound", None)
            if sound is None and getattr(obs, "text", None):
                sound = cochlea.text_sound(obs.text)
            if sound is not None:
                self.hearing = cochlea.Hearing(self.ear, sound)
        action, retina = self.choose(frames if (frames and self.eye is not None) else obs.image)
        self.pending = action, retina
        self._last_act = int(action)
        return action

    def _gaze_code(self, x):
        """Where the eye went (note 131, the orienting signal): 7 Gaussian bins over its horizontal offset from the
        centre, plus one unit for 'no saccade' (x = None); read by the striatum as its own territory (GAZE_CODE=1)."""
        c = np.zeros(8, np.float32)
        if x is None:
            c[7] = 1.0
        else:
            centres = np.linspace(0.05, 0.95, 7)
            c[:7] = np.exp(-((x - centres) ** 2) / (2 * 0.08 ** 2))
        self.b._gaze_code = c

    def _gaze_context(self, target):
        if os.environ.get("GAZE_CONTEXT", "full") == "target":
            # only where the burst points, and a constant: the gate learns fast whether looking pays here, shared
            # across situations, instead of separately for every picture (note 112)
            off = (np.asarray(target) - self.eye.gaze).astype(np.float32)
            return np.array([2 * off[0], 2 * off[1], np.linalg.norm(off), 1.0], np.float32)
        from striatal_projection import activity
        x = np.asarray(to_host(activity(self.b)), np.float32)
        x = x - x.mean()
        x = x / (np.linalg.norm(x) + 1e-6)
        off = (np.asarray(target) - self.eye.gaze).astype(np.float32)
        return np.concatenate([x, 2 * off, [np.linalg.norm(off), 1.0]]).astype(np.float32)

    def _gaze_gate(self, target):
        """Look at the burst's target or hold the gaze: p(look) = sigmoid(w . context); remembers the choice."""
        x = self._gaze_context(target)
        if os.environ.get("GAZE_RULE", "value") == "value":
            # value-based gate (note 111): a learned value for holding and for looking in this situation (caudate
            # action values; Lauwereyns et al. 2002); the better one wins, with some exploration kept
            q = getattr(self.b, "gaze_q", None)
            if q is None or q.shape != (2, x.size):
                q = self.b.gaze_q = np.zeros((2, x.size), np.float32)
            v = q @ x
            tau, eps = float(os.environ.get("GAZE_TAU", "0.05")), float(os.environ.get("GAZE_EPS", "0.05"))
            p = 1.0 / (1.0 + np.exp(-float(np.clip((v[1] - v[0]) / tau, -30, 30))))
            p = eps + (1 - 2 * eps) * p
            go = bool(self.gaze_rng.random() < p) if self.learn else p >= 0.5
            self.gaze_now = ("value", int(go), x)
            self.gaze_choices.append((go, p))
            return go
        w = getattr(self.b, "gaze_w", None)
        if w is None or w.shape != x.shape:
            w = self.b.gaze_w = np.zeros_like(x)
        p = 1.0 / (1.0 + np.exp(-float(w @ x)))
        go = bool(self.gaze_rng.random() < p) if self.learn else p >= 0.5
        self.gaze_now = (float(go) - p) * x   # the policy-gradient eligibility of this choice
        self.gaze_choices.append((go, p))
        return go

    def _gaze_teach(self, elig, delta, reward=None):
        if elig is None or not self.learn:
            return
        if isinstance(elig, tuple):   # value rule: at the outcome Q -> reward; later + gamma x the next situation's value
            _, o, x = elig
            q = self.b.gaze_q
            err = (float(reward) - float(q[o] @ x)) if reward is not None else float(delta)
            q[o] += self.gaze_lr * err * x / float(x @ x)
            return
        if getattr(self.b, "gaze_w", None) is not None:
            self.b.gaze_w += self.gaze_lr * float(delta) * elig

    def finish_turn(self, reward, info=None, sleep_every=None):
        if self.pending is None:
            raise ValueError("observe before reporting an outcome")
        action, retina = self.pending
        self.last_info = dict(info or {})
        food = self.last_info.get("food_reward", 0.0)
        if self.last_info.get("food_contact") and "HYP.AgRP" in self.b.g:
            # Pre-meal drive modulates only the food component of the outcome.
            balance = float(to_host(self.b.g["HYP.AgRP"].rate - self.b.g["HYP.POMC"].rate).mean())
            reward = np.clip(reward - food + food * balance, -1.0, 1.0)
        waiting = self.last_info.get("action_applied") is False
        if "TH.core" in self.b.g and waiting:
            # An unapplied motor command leaves the observed context in working memory.
            self.b.hold_context = True
        self.last_rpe = self.outcome(retina, action, reward)
        ch = getattr(self, "attn_feat", None)
        if float(reward) > 0 and getattr(self, "attn_ahead", None) is not None:
            # a reward is credited to the object being reached, straight ahead (as an animal learns what its food looks
            # like from what it is eating), not to wherever attention happened to be
            ch = self.attn_ahead
        if (self.learn and ch is not None and self.attended is not None and os.environ.get("SACCADE_READ") == "learned"
                and (float(self.last_rpe) > 0 or os.environ.get("ATTN_NEG", "0") == "1")
                and os.environ.get("ATTN_VALUE", "0") != "1"):
            # only better-than-expected outcomes teach it by default (note 131): the many slightly negative errors of
            # unrewarded steps otherwise erased what the rare rewards taught
            # value-driven attention (note 131): what the eye fixated before a better-than-expected outcome becomes
            # worth looking at (and worse-than-expected less so)
            self._teach_template(ch, float(self.last_rpe))
        if (self.bias_lr > 0 and not self.wm_moving and not self.moves and self.learn
                and getattr(self.b, "action_bias", None) is not None):
            self.b.action_bias[int(action)] += self.bias_lr * float(self.last_rpe)
            done_b = self.episode_over or bool(self.last_info.get("done", False))
            self.bias_prev = None if done_b else int(action)
        if self.gaze_learn:   # the gaze choice is credited with this outcome, and with the next situation's value
            self._gaze_teach(self.gaze_now, self.last_rpe, reward=reward)
            done_ = self.episode_over or bool(self.last_info.get("done", False))
            self.gaze_prev, self.gaze_now = (None if done_ else self.gaze_now), None
        if self.rules is not None and self.learn and self.rule_facts is not None:
            after = (self.last_info.get("final_body") or {}).get("state")
            if isinstance(after, dict):
                self.rules.observe(self.rule_facts, action, after)
            self.rule_facts = None
        wm = getattr(self, "active_wm", None)
        if wm is not None and self.wm_phi is not None and self.learn:
            o_ = self.last_info.get("outcome")
            if self.last_info.get("timeout"):
                pass   # a time limit is not where episodes end: don't teach the model that it is (note 97)
            elif self.episode_over or bool(self.last_info.get("done", False)):
                fb = self.last_info.get("final_body")
                if fb is not None and hasattr(wm, "set_goal") and "plan_parts" in fb:
                    # where the last step led, for planning toward other goals through it (note 137)
                    wm.observe(self.wm_phi, action, float(reward), None, o_, reached=self._held_phi(fb))
                else:
                    wm.observe(self.wm_phi, action, float(reward), None, o_)
            else:
                self.wm_prev = (self.wm_phi, action, float(reward), o_)
        # remember this turn for the next cue's temporal-difference credit, unless the episode ended here
        done = self.episode_over or bool(self.last_info.get("done", False))
        trace = getattr(self, "sensory_trace", None)
        vt = getattr(self, "value_trace", None)
        self.td_prev = None if (done or trace is None) else (trace, self._mot(action), vt if vt is not None else trace)
        if self.td_gamma > 0:
            if done or trace is None:
                self.td_hist = []
            else:
                decay = self.td_gamma * self.td_lambda
                self.td_hist = [[a, m, v, e * decay] for a, m, v, e in self.td_hist if e * decay > 0.05]
                self.td_hist.insert(0, [trace, self._mot(action), vt if vt is not None else trace, 1.0])
        if self.learn and trace is not None:
            # an episodic record of the turn (what was sensed, done and got), kept in order for sleep (note 105)
            self.episodes.append((trace, self._mot(action), vt if vt is not None else trace, float(reward), done))
            if len(self.episodes) > 400:
                self.episodes.pop(0)
        self.episode_over = False
        if getattr(self.b, "hold_context", False) and not waiting:
            self.b.hold_context = False
            self.b.clear_context_steps = 5
        self.turns_played += 1
        if sleep_every is None:
            sleep_every = 64 if "MS.theta" in self.b.g else 0
        if self.learn and (self.sleep_requested or (sleep_every and self.turns_played % sleep_every == 0)):
            self.b.replay_and_sleep()
            mode = os.environ.get("SLEEP_REPLAY", "0")
            if mode in ("critic", "full"):
                # the day's episodes replayed in reverse, teaching the critic (and with "full" the actions too)
                # (note 107; critic only works best: the next day's dopamine then teaches the actions)
                self.sleep_replay(passes=10, gain=1.0, actor=(mode == "full"))
            self.episodes = []
            self.sleep_requested = False
        self.pending = None
        return self.last_rpe

    def play(self, game, turns, sleep_every=None, log=None):
        """Continue the current episode across calls, including single-turn viewer updates."""
        if game is not self.game:
            self.game, self.next_observation = game, game.reset()
        rewards = []
        for _ in range(turns):
            action = self.begin_turn(self.next_observation)
            obs, reward, done, info = game.step(action)
            self.episode_over = bool(done)
            self.finish_turn(reward, info, sleep_every)
            rewards.append(reward)
            if log is not None:
                log.append({"turn": self.turn, "action": action, "reward": reward,
                            "dopamine": self.last_rpe, **info, **self.last})
            self.next_observation = game.reset() if done else obs
        return rewards
