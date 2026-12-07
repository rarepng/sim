struct SimParams
{
    float timeScale;
    uint subSteps;
    uint solver;
    uint count;
    float4 gravity;
    float4 wind;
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
    float3 rayo;
    float isClick;
    float3 rayd;
    float prevSubDt;
};

struct Motion
{
    float4 velocities;
    float4 oldPositions;
    float4 accelerations;
};

struct SymMat3
{
    float m00, m01, m02;
    float m11, m12;
    float m22;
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
StructuredBuffer<float> pinned;
[[vk::binding(6, 0)]]
StructuredBuffer<float4> dv_read;
[[vk::binding(7, 0)]]
RWStructuredBuffer<float4> dv_write;

SymMat3 sym3_diag(float v)
{
    SymMat3 m;
    m.m00 = v;
    m.m01 = 0.0;
    m.m02 = 0.0;
    m.m11 = v;
    m.m12 = 0.0;
    m.m22 = v;
    return m;
}

void sym3_add_spring(inout SymMat3 m, float3 d, float c_par, float c_perp)
{
    m.m00 += c_perp + c_par * d.x * d.x;
    m.m01 += c_par * d.x * d.y;
    m.m02 += c_par * d.x * d.z;
    m.m11 += c_perp + c_par * d.y * d.y;
    m.m12 += c_par * d.y * d.z;
    m.m22 += c_perp + c_par * d.z * d.z;
}

float3 sym3_solve(SymMat3 m, float3 r)
{
    float c00 = m.m11 * m.m22 - m.m12 * m.m12;
    float c01 = m.m02 * m.m12 - m.m01 * m.m22;
    float c02 = m.m01 * m.m12 - m.m02 * m.m11;
    float c11 = m.m00 * m.m22 - m.m02 * m.m02;
    float c12 = m.m01 * m.m02 - m.m00 * m.m12;
    float c22 = m.m00 * m.m11 - m.m01 * m.m01;

    float det = m.m00 * c00 + m.m01 * c01 + m.m02 * c02;
    if (abs(det) < 1e-12)
        return float3(0.0, 0.0, 0.0);
    float inv_det = 1.0 / det;

    return float3(
               c00 * r.x + c01 * r.y + c02 * r.z,
               c01 * r.x + c11 * r.y + c12 * r.z,
               c02 * r.x + c12 * r.y + c22 * r.z) *
           inv_det;
}

void copy_pinned(uint idx)
{
    positions_write[idx] = positions_read[idx];
    motions_write[idx] = motions_read[idx];
    dv_write[idx] = float4(0.0, 0.0, 0.0, 0.0);
}

void apply_floor_constraint(inout float3 pos, inout float3 vel, inout float3 oldPos)
{
    if (pos.y < -100.0)
    {
        pos.y = -100.0;
        if (vel.y < 0.0)
        {
            vel.y = -vel.y * 0.3;
            vel.x *= 0.9;
            vel.z *= 0.9;
        }
        oldPos.y = -100.0;
    }
}

float3 get_mouse_force(float3 pos, float3 vel)
{
    if (params.isClick < 0.5)
        return float3(0.0, 0.0, 0.0);

    float3 toPoint = pos - params.rayo;
    float proj = dot(toPoint, params.rayd);
    float3 pointOnRay = params.rayo + params.rayd * proj;

    float dist = length(pos - pointOnRay);
    float radius = 120.0;

    if (dist < radius)
    {
        float falloff = 1.0 - (dist / radius);
        falloff = falloff * falloff;
        float3 pull = (pointOnRay - pos) * 600.0 * falloff;
        float3 damp = -vel * 15.0 * falloff;
        return pull + damp;
    }
    return float3(0.0, 0.0, 0.0);
}

float3 spring_force_pair(uint neighborIdx, float3 myPos, float3 myVel, float restLen)
{
    float3 otherPos = positions_read[neighborIdx].xyz;
    float3 otherVel = motions_read[neighborIdx].velocities.xyz;

    float3 delta = myPos - otherPos;
    float len = length(delta);
    if (len < 0.0001)
        return float3(0.0, 0.0, 0.0);

    float3 dir = delta * (1.0 / len);
    float f_spring = (len - restLen) * params.stiffness;
    float f_damp = dot(myVel - otherVel, dir) * params.damping;
    return -dir * (f_spring + f_damp);
}

float3 compute_total_acceleration(uint idx, float3 pos, float3 vel, bool includeAirDrag)
{
    uint w = params.gridW;
    uint h = params.gridH;
    uint gx = idx % w;
    uint gy = idx / w;

    float rest = params.restLen * params.scale;
    float diagRest = rest * 1.41421356;

    float3 springF = float3(0.0, 0.0, 0.0);

    if (gx + 1 < w)
        springF += spring_force_pair(idx + 1, pos, vel, rest);
    if (gx > 0)
        springF += spring_force_pair(idx - 1, pos, vel, rest);
    if (gy + 1 < h)
        springF += spring_force_pair(idx + w, pos, vel, rest);
    if (gy > 0)
        springF += spring_force_pair(idx - w, pos, vel, rest);

    if (gx + 1 < w && gy + 1 < h)
        springF += spring_force_pair(idx + w + 1, pos, vel, diagRest);
    if (gx > 0 && gy + 1 < h)
        springF += spring_force_pair(idx + w - 1, pos, vel, diagRest);
    if (gx + 1 < w && gy > 0)
        springF += spring_force_pair(idx - w + 1, pos, vel, diagRest);
    if (gx > 0 && gy > 0)
        springF += spring_force_pair(idx - w - 1, pos, vel, diagRest);

    float3 mouseF = get_mouse_force(pos, vel);
    float3 acc = params.gravity.xyz + params.wind.xyz + (springF + mouseF) * (1.0 / params.mass);

    if (includeAirDrag)
    {
        float dragRate = -60.0 * log(clamp(params.global_damping, 0.01, 1.0));
        acc -= vel * dragRate;
    }

    return acc;
}

void accumulate_implicit_rhs(
    uint neighborIdx, float3 pos, float3 vel, float restLen, float dt,
    inout float3 b, inout SymMat3 D)
{
    float3 otherPos = positions_read[neighborIdx].xyz;
    float3 otherVel = (pinned[neighborIdx] > 0.5) ? float3(0.0) : motions_read[neighborIdx].velocities.xyz;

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
    sym3_add_spring(D, dir, c_par, c_perp);
}

void accumulate_implicit_matvec(
    uint neighborIdx, float3 pos, float3 dv_i, float restLen, float dt,
    inout float3 A_dv, inout SymMat3 D)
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

    float3 dv_j = (pinned[neighborIdx] > 0.5) ? float3(0.0) : dv_read[neighborIdx].xyz;
    float3 u = dv_i - dv_j;
    A_dv += dir * (c_par * dot(u, dir)) + u * c_perp;
    sym3_add_spring(D, dir, c_par, c_perp);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void cxextra(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;
    float3 oldPos = motions_read[idx].oldPositions.xyz;

    float3 newPos = pos;
    float3 newVel = vel;
    float3 newOldPos = pos;

    switch (params.solver)
    {
    case 0:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false);
        newPos = pos + vel * dt;
        newVel = (vel + acc * dt) * drag;
        newOldPos = newPos - newVel * dt;
        break;
    }
    case 1:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false);
        newVel = (vel + acc * dt) * drag;
        newPos = pos + newVel * dt;
        newOldPos = newPos - newVel * dt;
        break;
    }
    case 2:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false);
        float3 stepVec = (pos - oldPos) * drag;
        newPos = pos + stepVec + acc * (dt * dt);
        newOldPos = pos;
        newVel = (newPos - pos) * (1.0 / dt);
        break;
    }
    case 3:
    {
        float3 acc = compute_total_acceleration(idx, pos, vel, false);
        float dt_prev = max(params.prevSubDt, 1e-5);
        float3 expansion = (pos - oldPos) * (dt / dt_prev) * drag;
        newPos = pos + expansion + acc * (dt * (dt + dt_prev) * 0.5);
        newOldPos = pos;
        newVel = (newPos - pos) * (1.0 / dt);
        break;
    }
    case 4:
    {
        float3 a1 = compute_total_acceleration(idx, pos, vel, true);
        float3 x_mid = pos + vel * (dt * 0.5);
        float3 v_mid = vel + a1 * (dt * 0.5);
        float3 a2 = compute_total_acceleration(idx, x_mid, v_mid, true);
        newPos = pos + v_mid * dt;
        newVel = vel + a2 * dt;
        newOldPos = newPos - newVel * dt;
        break;
    }
    case 5:
    {
        float3 a1 = compute_total_acceleration(idx, pos, vel, true);
        float3 x2 = pos + vel * (dt * 0.5);
        float3 v2 = vel + a1 * (dt * 0.5);
        float3 a2 = compute_total_acceleration(idx, x2, v2, true);
        float3 x3 = pos + v2 * (dt * 0.5);
        float3 v3 = vel + a2 * (dt * 0.5);
        float3 a3 = compute_total_acceleration(idx, x3, v3, true);
        float3 x4 = pos + v3 * dt;
        float3 v4 = vel + a3 * dt;
        float3 a4 = compute_total_acceleration(idx, x4, v4, true);
        newPos = pos + (vel + v2 * 2.0 + v3 * 2.0 + v4) * (dt / 6.0);
        newVel = vel + (a1 + a2 * 2.0 + a3 * 2.0 + a4) * (dt / 6.0);
        newOldPos = newPos - newVel * dt;
        break;
    }
    default:
        break;
    }

    apply_floor_constraint(newPos, newVel, newOldPos);

    positions_write[idx] = float4(newPos, 1.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newOldPos, 0.0);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void vv_pass1(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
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

    apply_floor_constraint(newPos, v_half, oldPos);

    positions_write[idx] = float4(newPos, 1.0);
    motions_write[idx].velocities = float4(v_half, 0.0);
    motions_write[idx].oldPositions = float4(oldPos, 0.0);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void vv_pass2(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 v_half = motions_read[idx].velocities.xyz;

    float3 newAcc = compute_total_acceleration(idx, pos, v_half, false);
    float3 newVel = (v_half + newAcc * (dt * 0.5)) * drag;

    positions_write[idx] = float4(pos, 1.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(pos - newVel * dt, 0.0);
    motions_write[idx].accelerations = float4(newAcc, 0.0);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void implicit_setup(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;

    float3 acc = compute_total_acceleration(idx, pos, vel, false);
    float3 b = acc * (params.mass * dt);
    SymMat3 D = sym3_diag(params.mass);

    uint w = params.gridW;
    uint h = params.gridH;
    uint gx = idx % w;
    uint gy = idx / w;
    float rest = params.restLen * params.scale;
    float diagRest = rest * 1.41421356;

    if (gx + 1 < w)
        accumulate_implicit_rhs(idx + 1, pos, vel, rest, dt, b, D);
    if (gx > 0)
        accumulate_implicit_rhs(idx - 1, pos, vel, rest, dt, b, D);
    if (gy + 1 < h)
        accumulate_implicit_rhs(idx + w, pos, vel, rest, dt, b, D);
    if (gy > 0)
        accumulate_implicit_rhs(idx - w, pos, vel, rest, dt, b, D);
    if (gx + 1 < w && gy + 1 < h)
        accumulate_implicit_rhs(idx + w + 1, pos, vel, diagRest, dt, b, D);
    if (gx > 0 && gy + 1 < h)
        accumulate_implicit_rhs(idx + w - 1, pos, vel, diagRest, dt, b, D);
    if (gx + 1 < w && gy > 0)
        accumulate_implicit_rhs(idx - w + 1, pos, vel, diagRest, dt, b, D);
    if (gx > 0 && gy > 0)
        accumulate_implicit_rhs(idx - w - 1, pos, vel, diagRest, dt, b, D);

    positions_write[idx] = float4(pos, 1.0);
    motions_write[idx].velocities = motions_read[idx].velocities;
    motions_write[idx].oldPositions = motions_read[idx].oldPositions;
    motions_write[idx].accelerations = float4(b, 0.0);
    dv_write[idx] = float4(sym3_solve(D, b), 0.0);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void implicit_jacobi(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float3 pos = positions_read[idx].xyz;
    float3 dv_i = dv_read[idx].xyz;
    float3 b = motions_read[idx].accelerations.xyz;

    float3 A_dv = dv_i * params.mass;
    SymMat3 D = sym3_diag(params.mass);

    uint w = params.gridW;
    uint h = params.gridH;
    uint gx = idx % w;
    uint gy = idx / w;
    float rest = params.restLen * params.scale;
    float diagRest = rest * 1.41421356;

    if (gx + 1 < w)
        accumulate_implicit_matvec(idx + 1, pos, dv_i, rest, dt, A_dv, D);
    if (gx > 0)
        accumulate_implicit_matvec(idx - 1, pos, dv_i, rest, dt, A_dv, D);
    if (gy + 1 < h)
        accumulate_implicit_matvec(idx + w, pos, dv_i, rest, dt, A_dv, D);
    if (gy > 0)
        accumulate_implicit_matvec(idx - w, pos, dv_i, rest, dt, A_dv, D);
    if (gx + 1 < w && gy + 1 < h)
        accumulate_implicit_matvec(idx + w + 1, pos, dv_i, diagRest, dt, A_dv, D);
    if (gx > 0 && gy + 1 < h)
        accumulate_implicit_matvec(idx + w - 1, pos, dv_i, diagRest, dt, A_dv, D);
    if (gx + 1 < w && gy > 0)
        accumulate_implicit_matvec(idx - w + 1, pos, dv_i, diagRest, dt, A_dv, D);
    if (gx > 0 && gy > 0)
        accumulate_implicit_matvec(idx - w - 1, pos, dv_i, diagRest, dt, A_dv, D);

    float3 r = b - A_dv;
    float3 step_dv = sym3_solve(D, r);

    positions_write[idx] = positions_read[idx];
    motions_write[idx] = motions_read[idx];
    dv_write[idx] = float4(dv_i + step_dv * 0.667, 0.0);
}

[shader("compute")]
[[numthreads(64, 1, 1)]]
void implicit_apply(uint3 tid: SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= params.count)
        return;
    if (pinned[idx] > 0.5)
    {
        copy_pinned(idx);
        return;
    }

    float dt = params.simDt / float(params.subSteps);
    float drag = pow(clamp(params.global_damping, 0.01, 1.0), dt * 60.0);

    float3 pos = positions_read[idx].xyz;
    float3 vel = motions_read[idx].velocities.xyz;
    float3 dv = dv_read[idx].xyz;

    float3 newVel = (vel + dv) * drag;
    float3 newPos = pos + newVel * dt;
    float3 newOldPos = newPos - newVel * dt;

    apply_floor_constraint(newPos, newVel, newOldPos);

    positions_write[idx] = float4(newPos, 1.0);
    motions_write[idx].velocities = float4(newVel, 0.0);
    motions_write[idx].oldPositions = float4(newOldPos, 0.0);
    motions_write[idx].accelerations = float4(0.0, 0.0, 0.0, 0.0);
    dv_write[idx] = float4(0.0, 0.0, 0.0, 0.0);
}
