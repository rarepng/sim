struct SimParams
{
    float timeScale;
    uint subSteps;
    uint solver;
    uint count;
    float4 gravity;
    float mass;
    float stiffness;
    float damping;
    float simDt;
    uint gridW;
    uint gridH;
    float restLen;
    float scale;
    float global_damping;
    uint scount;
    uint acount;
    uint useTicks;
    uint editCount;
};

struct Motion
{
    float4 velocities;
    float4 oldPositions;
    float4 accelerations;
};

struct Edit
{
    float4 pos;
    uint4 info;
};

[[vk::binding(0, 0)]]
ConstantBuffer<SimParams> params;
[[vk::binding(1, 0)]]
StructuredBuffer<float4> positions_read;
[[vk::binding(2, 0)]]
RWStructuredBuffer<float4> positions_write;
[[vk::binding(3, 0)]]
StructuredBuffer<Motion> motions_read;
[[vk::binding(4, 0)]]
RWStructuredBuffer<Motion> motions_write;
[[vk::binding(5, 0)]]
RWStructuredBuffer<float4> scratch;
[[vk::binding(6, 0)]]
RWStructuredBuffer<float> reduce;
[[vk::binding(7, 0)]]
StructuredBuffer<Edit> edits;

static const uint WG = 64;

static const uint RK_AX = 0;
static const uint RK_AV = 1;
static const uint RK_BX = 2;
static const uint RK_BV = 3;
static const uint RK_SX = 4;
static const uint RK_SV = 5;
static const uint CG_X = 0;
static const uint CG_R = 1;
static const uint CG_Z = 2;
static const uint CG_P = 3;
static const uint CG_Q = 4;
static const uint CG_INV = 5;

static const uint R_DELTA = 0;
static const uint R_DELTA0 = 1;
static const uint R_ALPHA = 2;
static const uint R_BETA = 3;
static const uint R_ACTIVE = 4;
static const uint R_EXPLODED = 5;
static const uint R_PARTIALS = 8;

static const uint EDIT_PIN = 1;
static const uint EDIT_POS = 2;

static const uint SRC_MAIN = 0;
static const uint SRC_A = 1;
static const uint SRC_B = 2;

groupshared float red_tmp[64];

bool is_pinned(uint idx)
{
    return positions_read[idx].w > 0.5;
}

float3 state_pos(uint idx, uint src)
{
    if (src == SRC_A)
        return scratch[RK_AX * params.count + idx].xyz;
    if (src == SRC_B)
        return scratch[RK_BX * params.count + idx].xyz;
    return positions_read[idx].xyz;
}

float3 state_vel(uint idx, uint src)
{
    if (src == SRC_A)
        return scratch[RK_AV * params.count + idx].xyz;
    if (src == SRC_B)
        return scratch[RK_BV * params.count + idx].xyz;
    return motions_read[idx].velocities.xyz;
}

void copy_pinned(uint idx)
{
    positions_write[idx] = positions_read[idx];
    motions_write[idx] = motions_read[idx];
}

// everything goes to the void now
// void apply_floor_constraint(inout float3 pos, inout float3 vel, inout float3 oldPos)
// {
//     if (pos.y < -100.0)
//     {
//         pos.y = -100.0;
//         if (vel.y < 0.0)
//         {
//             vel.y = -vel.y * 0.3;
//             vel.x *= 0.9;
//             vel.z *= 0.9;
//         }
//         oldPos.y = -100.0;
//     }
// }

float3 spring_force_pair(uint neighborIdx, float3 myPos, float3 myVel, float restLen, uint src)
{
    float3 otherPos = state_pos(neighborIdx, src);
    float3 otherVel = state_vel(neighborIdx, src);

    float3 delta = myPos - otherPos;
    float len = length(delta);
    if (len < 0.0001)
        return float3(0.0, 0.0, 0.0);

    float3 dir = delta * (1.0 / len);
    float f_spring = (len - restLen) * params.stiffness;
    float f_damp = dot(myVel - otherVel, dir) * params.damping;
    return -dir * (f_spring + f_damp);
}

float3 compute_total_acceleration(uint idx, float3 pos, float3 vel, bool includeAirDrag, uint src)
{
    uint w = params.gridW;
    uint h = params.gridH;
    uint gx = idx % w;
    uint gy = idx / w;

    float rest = params.restLen * params.scale;
    float diagRest = rest * 1.41421356;

    float3 springF = float3(0.0, 0.0, 0.0);

    if (gx + 1 < w)
        springF += spring_force_pair(idx + 1, pos, vel, rest, src);
    if (gx > 0)
        springF += spring_force_pair(idx - 1, pos, vel, rest, src);
    if (gy + 1 < h)
        springF += spring_force_pair(idx + w, pos, vel, rest, src);
    if (gy > 0)
        springF += spring_force_pair(idx - w, pos, vel, rest, src);

    if (gx + 1 < w && gy + 1 < h)
        springF += spring_force_pair(idx + w + 1, pos, vel, diagRest, src);
    if (gx > 0 && gy + 1 < h)
        springF += spring_force_pair(idx + w - 1, pos, vel, diagRest, src);
    if (gx + 1 < w && gy > 0)
        springF += spring_force_pair(idx - w + 1, pos, vel, diagRest, src);
    if (gx > 0 && gy > 0)
        springF += spring_force_pair(idx - w - 1, pos, vel, diagRest, src);

    float3 acc = params.gravity.xyz + springF * (1.0 / params.mass);

    if (includeAirDrag)
    {
        float dragRate = -60.0 * log(clamp(params.global_damping, 0.01, 1.0));
        acc -= vel * dragRate;
    }

    return acc;
}

float3 cg_direction(uint idx, float beta)
{
    uint n = params.count;
    return scratch[CG_Z * n + idx].xyz + scratch[CG_P * n + idx].xyz * beta;
}

void accumulate_implicit_rhs(
    uint neighborIdx, float3 pos, float3 vel, float restLen, float dt,
    inout float3 b, inout float3 diag)
{
    float3 otherPos = positions_read[neighborIdx].xyz;
    float3 otherVel = is_pinned(neighborIdx) ? float3(0.0) : motions_read[neighborIdx].velocities.xyz;

    float3 delta = pos - otherPos;
    float len = length(delta);
    if (len < 0.0001)
        return;

    float3 dir = delta * (1.0 / len);
    float w_perp = max(0.0, 1.0 - restLen / len);
    float h2k = dt * dt * params.stiffness;
    float c_perp = h2k * w_perp;
    float c_par = h2k + dt * params.damping - c_perp;

    float3 dv_rel = vel - otherVel;
    b -= dir * (h2k * (1.0 - w_perp) * dot(dv_rel, dir)) + dv_rel * c_perp;
    diag += c_par * dir * dir + c_perp;
}

void accumulate_implicit_matvec(
    uint neighborIdx, float3 pos, float3 p_i, float restLen, float dt, float beta,
    inout float3 q)
{
    float3 otherPos = positions_read[neighborIdx].xyz;
    float3 delta = pos - otherPos;
    float len = length(delta);
    if (len < 0.0001)
        return;

    float3 dir = delta * (1.0 / len);
    float w_perp = max(0.0, 1.0 - restLen / len);
    float h2k = dt * dt * params.stiffness;
    float c_perp = h2k * w_perp;
    float c_par = h2k + dt * params.damping - c_perp;

    float3 u = p_i - cg_direction(neighborIdx, beta);
    q += dir * (c_par * dot(u, dir)) + u * c_perp;
}

float wg_sum(uint lid, float v)
{
    red_tmp[lid] = v;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = WG / 2; s > 0; s >>= 1)
    {
        if (lid < s)
            red_tmp[lid] += red_tmp[lid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return red_tmp[0];
}

float partials_total(uint lid)
{
    uint groups = (params.count + WG - 1) / WG;
    float s = 0.0;
    for (uint g = lid; g < groups; g += WG)
        s += reduce[R_PARTIALS + g];
    return wg_sum(lid, s);
}

void write_partial(uint lid, uint group, float v)
{
    float s = wg_sum(lid, v);
    if (lid == 0)
        reduce[R_PARTIALS + group] = s;
}

void rk_stage(uint idx, uint src, uint dst, float c, float w)
{
    uint n = params.count;
    float dt = params.simDt / float(params.subSteps);
    float3 kx = float3(0.0, 0.0, 0.0);
    float3 kv = float3(0.0, 0.0, 0.0);
    if (!is_pinned(idx))
    {
        kx = state_vel(idx, src);
        kv = compute_total_acceleration(idx, state_pos(idx, src), kx, true, src);
    }

    uint x = dst == SRC_A ? RK_AX : RK_BX;
    scratch[x * n + idx] = float4(positions_read[idx].xyz + kx * (dt * c), 0.0);
    scratch[(x + 1) * n + idx] = float4(motions_read[idx].velocities.xyz + kv * (dt * c), 0.0);

    float3 sx = kx;
    float3 sv = kv;
    if (w != 0.0)
    {
        sx = scratch[RK_SX * n + idx].xyz + kx * w;
        sv = scratch[RK_SV * n + idx].xyz + kv * w;
    }
    scratch[RK_SX * n + idx] = float4(sx, 0.0);
    scratch[RK_SV * n + idx] = float4(sv, 0.0);
}

bool non_finite(float v)
{
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cxextra(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;
    float3 oldPos = motions_read[idx].oldPositions.xyz;
    float prevDt = motions_read[idx].oldPositions.w;

    float3 newPos = pos;
    float3 newVel = vel;
    float3 newOldPos = pos;

    switch (params.solver)
    {
    case 0:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false, SRC_MAIN);
        newPos = pos + vel * dt;
        newVel = (vel + acc * dt) * drag;
        newOldPos = newPos - newVel * dt;
        break;
    }
    case 1:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false, SRC_MAIN);
        newVel = (vel + acc * dt) * drag;
        newPos = pos + newVel * dt;
        newOldPos = newPos - newVel * dt;
        break;
    }
    case 2:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false, SRC_MAIN);
        float3 stepVec = (pos - oldPos) * drag;
        newPos = pos + stepVec + acc * (dt * dt);
        newOldPos = pos;
        newVel = (newPos - pos) * (1.0 / dt);
        break;
    }
    case 3:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false, SRC_MAIN);
        float dt_prev = prevDt < 1e-5 ? dt : prevDt;
        float3 expansion = (pos - oldPos) * (dt / dt_prev) * drag;
        newPos = pos + expansion + acc * (dt * (dt + dt_prev) * 0.5);
        newOldPos = pos;
        newVel = (newPos - pos) * (1.0 / dt);
        break;
    }
    default:
        break;
    }

    // apply_floor_constraint(newPos, newVel, newOldPos);

    positions_write[idx] = float4(newPos, 0.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newOldPos, dt);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void vv_pass1(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;
    float3 acc = motions_read[idx].accelerations.xyz;

    float3 v_half = vel + acc * (dt * 0.5);
    float3 newPos = pos + v_half * dt;
    float3 oldPos = pos;

    // apply_floor_constraint(newPos, v_half, oldPos);

    positions_write[idx] = float4(newPos, 0.0);
    motions_write[idx].velocities = float4(v_half, 0.0);
    motions_write[idx].oldPositions = float4(oldPos, motions_read[idx].oldPositions.w);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void vv_pass2(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 v_half = motions_read[idx].velocities.xyz;

    float3 newAcc = compute_total_acceleration(idx, pos, v_half, false, SRC_MAIN);
    float3 newVel = (v_half + newAcc * (dt * 0.5)) * drag;

    positions_write[idx] = float4(pos, 0.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(pos - newVel * dt, dt);
    motions_write[idx].accelerations = float4(newAcc, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void vv_prime(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;

    positions_write[idx] = positions_read[idx];
    motions_write[idx] = motions_read[idx];
    float3 acc = float3(0.0, 0.0, 0.0);
    if (!is_pinned(idx))
        acc = compute_total_acceleration(idx, positions_read[idx].xyz, motions_read[idx].velocities.xyz, false, SRC_MAIN);
    motions_write[idx].accelerations = float4(acc, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void rk_stage1(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    rk_stage(idx, SRC_MAIN, SRC_A, 0.5, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void rk4_stage2(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    rk_stage(idx, SRC_A, SRC_B, 0.5, 2.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void rk4_stage3(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    rk_stage(idx, SRC_B, SRC_A, 1.0, 2.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void rk4_final(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    uint n = params.count;
    float dt = params.simDt / float(params.subSteps);
    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;

    float3 k4x = state_vel(idx, SRC_A);
    float3 k4v = compute_total_acceleration(idx, state_pos(idx, SRC_A), k4x, true, SRC_A);
    float dt6 = dt / 6.0;
    float3 newPos = pos + (scratch[RK_SX * n + idx].xyz + k4x) * dt6;
    float3 newVel = vel + (scratch[RK_SV * n + idx].xyz + k4v) * dt6;

    positions_write[idx] = float4(newPos, 0.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newPos - newVel * dt, dt);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void rk2_final(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;

    float3 k2x = state_vel(idx, SRC_A);
    float3 k2v = compute_total_acceleration(idx, state_pos(idx, SRC_A), k2x, true, SRC_A);
    float3 newPos = pos + k2x * dt;
    float3 newVel = vel + k2v * dt;

    positions_write[idx] = float4(newPos, 0.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newPos - newVel * dt, dt);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void implicit_setup(uint3 tid: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint idx = tid.x;
    uint n = params.count;
    float rz = 0.0;
    if (idx < n)
    {
        float3 r = float3(0.0, 0.0, 0.0);
        float3 inv = float3(0.0, 0.0, 0.0);
        if (!is_pinned(idx))
        {
            float dt = params.simDt / float(params.subSteps);
            float3 pos = positions_read[idx].xyz;
            float3 vel = motions_read[idx].velocities.xyz;

            float3 acc = compute_total_acceleration(idx, pos, vel, false, SRC_MAIN);
            float3 b = acc * (params.mass * dt);
            float3 diag = float3(params.mass, params.mass, params.mass);

            uint w = params.gridW;
            uint h = params.gridH;
            uint gx = idx % w;
            uint gy = idx / w;
            float rest = params.restLen * params.scale;
            float diagRest = rest * 1.41421356;

            if (gx + 1 < w)
                accumulate_implicit_rhs(idx + 1, pos, vel, rest, dt, b, diag);
            if (gx > 0)
                accumulate_implicit_rhs(idx - 1, pos, vel, rest, dt, b, diag);
            if (gy + 1 < h)
                accumulate_implicit_rhs(idx + w, pos, vel, rest, dt, b, diag);
            if (gy > 0)
                accumulate_implicit_rhs(idx - w, pos, vel, rest, dt, b, diag);
            if (gx + 1 < w && gy + 1 < h)
                accumulate_implicit_rhs(idx + w + 1, pos, vel, diagRest, dt, b, diag);
            if (gx > 0 && gy + 1 < h)
                accumulate_implicit_rhs(idx + w - 1, pos, vel, diagRest, dt, b, diag);
            if (gx + 1 < w && gy > 0)
                accumulate_implicit_rhs(idx - w + 1, pos, vel, diagRest, dt, b, diag);
            if (gx > 0 && gy > 0)
                accumulate_implicit_rhs(idx - w - 1, pos, vel, diagRest, dt, b, diag);

            inv = float3(1.0 / diag.x, 1.0 / diag.y, 1.0 / diag.z);
            r = b;
            rz = dot(r, r * inv);
        }
        scratch[CG_X * n + idx] = float4(0.0, 0.0, 0.0, 0.0);
        scratch[CG_R * n + idx] = float4(r, 0.0);
        scratch[CG_Z * n + idx] = float4(r * inv, 0.0);
        scratch[CG_P * n + idx] = float4(0.0, 0.0, 0.0, 0.0);
        scratch[CG_INV * n + idx] = float4(inv, 0.0);
    }
    write_partial(lid.x, gid.x, rz);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cg_init(uint3 lid: SV_GroupThreadID)
{
    float d = partials_total(lid.x);
    if (lid.x == 0)
    {
        reduce[R_DELTA] = d;
        reduce[R_DELTA0] = d;
        reduce[R_BETA] = 0.0;
        reduce[R_ACTIVE] = (d > 1e-6 * d && d > 1e-12) ? 1.0 : 0.0;
    }
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cg_matvec(uint3 tid: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint idx = tid.x;
    float pq = 0.0;
    if (reduce[R_ACTIVE] > 0.5 && idx < params.count && !is_pinned(idx))
    {
        float dt = params.simDt / float(params.subSteps);
        float beta = reduce[R_BETA];
        float3 pos = positions_read[idx].xyz;
        float3 p_i = cg_direction(idx, beta);
        float3 q = p_i * params.mass;

        uint w = params.gridW;
        uint h = params.gridH;
        uint gx = idx % w;
        uint gy = idx / w;
        float rest = params.restLen * params.scale;
        float diagRest = rest * 1.41421356;

        if (gx + 1 < w)
            accumulate_implicit_matvec(idx + 1, pos, p_i, rest, dt, beta, q);
        if (gx > 0)
            accumulate_implicit_matvec(idx - 1, pos, p_i, rest, dt, beta, q);
        if (gy + 1 < h)
            accumulate_implicit_matvec(idx + w, pos, p_i, rest, dt, beta, q);
        if (gy > 0)
            accumulate_implicit_matvec(idx - w, pos, p_i, rest, dt, beta, q);
        if (gx + 1 < w && gy + 1 < h)
            accumulate_implicit_matvec(idx + w + 1, pos, p_i, diagRest, dt, beta, q);
        if (gx > 0 && gy + 1 < h)
            accumulate_implicit_matvec(idx + w - 1, pos, p_i, diagRest, dt, beta, q);
        if (gx + 1 < w && gy > 0)
            accumulate_implicit_matvec(idx - w + 1, pos, p_i, diagRest, dt, beta, q);
        if (gx > 0 && gy > 0)
            accumulate_implicit_matvec(idx - w - 1, pos, p_i, diagRest, dt, beta, q);

        scratch[CG_Q * params.count + idx] = float4(q, 0.0);
        pq = dot(p_i, q);
    }
    write_partial(lid.x, gid.x, pq);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cg_alpha(uint3 lid: SV_GroupThreadID)
{
    float pq = partials_total(lid.x);
    if (lid.x == 0 && reduce[R_ACTIVE] > 0.5)
    {
        if (pq < 1e-12)
            reduce[R_ACTIVE] = 0.0;
        else
            reduce[R_ALPHA] = reduce[R_DELTA] / pq;
    }
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cg_update(uint3 tid: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint idx = tid.x;
    uint n = params.count;
    float rz = 0.0;
    if (reduce[R_ACTIVE] > 0.5 && idx < n && !is_pinned(idx))
    {
        float alpha = reduce[R_ALPHA];
        float3 p = cg_direction(idx, reduce[R_BETA]);
        float3 x = scratch[CG_X * n + idx].xyz + p * alpha;
        float3 r = scratch[CG_R * n + idx].xyz - scratch[CG_Q * n + idx].xyz * alpha;
        float3 z = r * scratch[CG_INV * n + idx].xyz;
        scratch[CG_P * n + idx] = float4(p, 0.0);
        scratch[CG_X * n + idx] = float4(x, 0.0);
        scratch[CG_R * n + idx] = float4(r, 0.0);
        scratch[CG_Z * n + idx] = float4(z, 0.0);
        rz = dot(r, z);
    }
    write_partial(lid.x, gid.x, rz);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void cg_beta(uint3 lid: SV_GroupThreadID)
{
    float d = partials_total(lid.x);
    if (lid.x == 0 && reduce[R_ACTIVE] > 0.5)
    {
        reduce[R_BETA] = d / reduce[R_DELTA];
        reduce[R_DELTA] = d;
        float d0 = reduce[R_DELTA0];
        reduce[R_ACTIVE] = (d > 1e-6 * d0 && d > 1e-12) ? 1.0 : 0.0;
    }
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void implicit_apply(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (is_pinned(idx))
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;
    float3 dv = scratch[CG_X * params.count + idx].xyz;

    float3 newVel = (vel + dv) * drag;
    float3 newPos = pos + newVel * dt;
    float3 newOldPos = newPos - newVel * dt;

    // apply_floor_constraint(newPos, newVel, newOldPos);

    positions_write[idx] = float4(newPos, 0.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newOldPos, dt);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void apply_edits(uint3 tid: SV_DispatchThreadID)
{
    uint e = tid.x;
    if (e >= params.editCount)
        return;
    Edit ed = edits[e];
    uint idx = ed.info.x;

    float4 p = positions_write[idx];
    if ((ed.info.y & EDIT_POS) != 0)
        p = float4(ed.pos.xyz, p.w);
    if ((ed.info.y & EDIT_PIN) != 0)
        p.w = float(ed.info.z);
    positions_write[idx] = p;

    Motion m = motions_write[idx];
    m.velocities = float4(0.0, 0.0, 0.0, m.velocities.w);
    m.oldPositions = float4(p.xyz, m.oldPositions.w);
    m.accelerations = float4(0.0, 0.0, 0.0, m.accelerations.w);
    motions_write[idx] = m;
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void check_finite(uint3 tid: SV_DispatchThreadID, uint3 lid: SV_GroupThreadID, uint3 gid: SV_GroupID)
{
    uint idx = tid.x;
    float bad = 0.0;
    if (idx < params.count)
    {
        float3 p = positions_read[idx].xyz;
        if (non_finite(p.x) || non_finite(p.y) || non_finite(p.z))
            bad = 1.0;
    }
    write_partial(lid.x, gid.x, bad);
}

[[numthreads(64, 1, 1)]]
[shader("compute")]
void check_finite_reduce(uint3 lid: SV_GroupThreadID)
{
    float bad = partials_total(lid.x);
    if (lid.x == 0)
        reduce[R_EXPLODED] = bad > 0.5 ? 1.0 : 0.0;
}
