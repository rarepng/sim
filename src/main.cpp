#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <emscripten/bind.h>
#include <vector>



enum SolverType {
	SOLVER_EXPLICIT_EULER = 0,
	SOLVER_SYMPLECTIC_EULER = 1,
	SOLVER_VERLET = 2,
	SOLVER_TIME_CORRECTED_VERLET = 3,
	SOLVER_RK2 = 4,
	SOLVER_RK4 = 5,
	SOLVER_IMPLICIT_EULER = 6,
	SOLVER_VELOCITY_VERLET = 7,
	SOLVER_COUNT
};

struct Vec3 {
	float x, y, z;
	constexpr Vec3 operator+(Vec3 o) const {
		return {x + o.x, y + o.y, z + o.z};
	}
	constexpr Vec3 operator-(Vec3 o) const {
		return {x - o.x, y - o.y, z - o.z};
	}
	constexpr Vec3 operator*(float s) const {
		return {x * s, y * s, z * s};
	}
	Vec3 &operator+=(Vec3 o) {
		x += o.x;
		y += o.y;
		z += o.z;
		return *this;
	}
	Vec3 &operator-=(Vec3 o) {
		x -= o.x;
		y -= o.y;
		z -= o.z;
		return *this;
	}
	[[nodiscard]] constexpr float dot(Vec3 o) const {
		return x * o.x + y * o.y + z * o.z;
	}
	[[nodiscard]] float length() const {
		return std::sqrt(x * x + y * y + z * z);
	}
};

struct Particle {
	Vec3 pos, old_pos, acc;
	Vec3 vel{0, 0, 0};
	float mass = 1.0f;
	float is_pinned = 0.0f;
	float prev_dt = 1.0f / 60.0f;
	float padding;
};


static_assert(sizeof(Particle) == 16 * sizeof(float), "update P_STRIDE in main.ts");
static_assert(offsetof(Particle, is_pinned) == 13 * sizeof(float), "update is_pinned offset in main.ts");

struct Spring {
	int p1, p2;
	float rest_len, k, damp;
};

class PhysicsWorld {
	std::vector<Particle> particles;
	std::vector<Spring> springs;
	struct ImplicitSpring {
		int p1, p2;
		Vec3 dir;
		float c_par;   
		float c_perp;  
	};

	std::vector<ImplicitSpring> imp_springs;
	std::vector<Vec3> cg_b, cg_x, cg_r, cg_z, cg_p, cg_q, cg_inv_diag;

	std::vector<Vec3> rk_x, rk_v, rk_k1x, rk_k1v, rk_k2x, rk_k2v, rk_k3x, rk_k3v, rk_k4x, rk_k4v;

	
	
	
	
	void compute_acc(const std::vector<Vec3> &xs, const std::vector<Vec3> &vs, std::vector<Vec3> &out) {
		const float drag_rate = -60.0f * std::log(std::clamp(global_damping, 0.01f, 1.0f));
		const size_t n = particles.size();
		for (size_t i = 0; i < n; ++i) out[i] = {0, 0, 0};

		for (const auto &s : springs) {
			Vec3 delta = xs[s.p1] - xs[s.p2];
			float dist = delta.length();
			if (dist < 1e-4f) continue;

			Vec3 dir = delta * (1.0f / dist);
			float f = (dist - s.rest_len) * s.k + (vs[s.p1] - vs[s.p2]).dot(dir) * s.damp;
			Vec3 force = dir * f;
			out[s.p1] -= force;
			out[s.p2] += force;
		}

		for (size_t i = 0; i < n; ++i) {
			const auto &p = particles[i];
			out[i] = (p.is_pinned > 0.5f) ? Vec3{0, 0, 0}
			                              : gravity + wind - vs[i] * drag_rate + out[i] * (1.0f / p.mass);
		}
	}

	Vec3 gravity{0.0f, -9.81f, 0.0f};
	Vec3 wind{0.0f, 0.0f, 0.0f};

	float global_damping = 0.99f;
	int sub_steps = 8;

	SolverType current_solver = SOLVER_VERLET;

	float accumulator = 0.0f;

	float sim_dt = 1.0f / 60.0f;
	bool use_ticks = false;

	// no more floor
	// float floor_y = -900.0f;

public:
	PhysicsWorld() {
		particles.reserve(1000);
		springs.reserve(3000);
	}
	void set_sim_dt(float dt) {
		sim_dt = std::max(1e-5f, dt);
	}

	void set_use_ticks(bool v) {
		use_ticks = v;
		accumulator = 0.0f;
	}

	void set_solver(int type) {
		if (type < 0 || type >= SOLVER_COUNT) return; 
		current_solver = static_cast<SolverType>(type);
		prime_velocity_verlet();
	}

	void set_pinned(int i, bool pin) {
		if (i >= 0 && i < static_cast<int>(particles.size())) {
			particles[i].is_pinned = pin ? 1.0f : 0.0f;
			particles[i].old_pos = particles[i].pos;
			particles[i].vel = {0, 0, 0};
			particles[i].acc = {0, 0, 0};
		}
	}

	void set_particle_pos(int i, float x, float y, float z) {
		if (i >= 0 && i < static_cast<int>(particles.size())) {
			particles[i].pos = {x, y, z};
			particles[i].old_pos = {x, y, z};
			particles[i].vel = {0, 0, 0};
			particles[i].acc = {0, 0, 0};
		}
	}


	void update(float frame_dt, float time_scale) {
		if (!use_ticks) {
			
			accumulator += std::min(frame_dt, 0.1f) * time_scale;
			constexpr int max_steps = 8;
			int steps = 0;
			while (accumulator >= sim_dt && steps < max_steps) {
				step(sim_dt);
				accumulator -= sim_dt;
				++steps;
			}
			
			// drop
			if (steps == max_steps) accumulator = std::fmod(accumulator, sim_dt);
		} else {
			
			step(sim_dt * time_scale);
		}
	}
	void step(float dt) {
		dt = std::min(dt, 0.1f);
		float sub_dt = dt / sub_steps;

		for (int i = 0; i < sub_steps; ++i) {

			if (current_solver == SOLVER_VELOCITY_VERLET) {
				integrate_velocity_verlet_pass1(sub_dt);

				// solve_constraints(sub_dt);

				apply_forces();
				solve_springs();

				integrate_velocity_verlet_pass2(sub_dt);

				continue;
			}

			if (current_solver != SOLVER_RK2 && current_solver != SOLVER_RK4) {
				apply_forces();
				solve_springs();
			}

			switch (current_solver) {
			case SOLVER_EXPLICIT_EULER:
				integrate_explicit_euler(sub_dt);
				break;
			case SOLVER_SYMPLECTIC_EULER:
				integrate_symplectic_euler(sub_dt);
				break;
			case SOLVER_VERLET:
				integrate_verlet(sub_dt);
				break;
			case SOLVER_TIME_CORRECTED_VERLET:
				integrate_tc_verlet(sub_dt);
				break;
			case SOLVER_RK2:
				integrate_rk2(sub_dt);
				break;
			case SOLVER_RK4:
				integrate_rk4(sub_dt);
				break;
			case SOLVER_IMPLICIT_EULER:
				integrate_implicit_euler(sub_dt);
				break;
			default:
				break;
			}

			// solve_constraints(sub_dt);
		}
	}

	void set_gravity(float x, float y, float z) {
		gravity = {x, y, z};
	}
	void set_wind(float x, float y, float z) {
		wind = {x, y, z};
	}
	void set_damping(float d) {
		
		global_damping = std::clamp(d, 0.01f, 1.0f);
	}
	void set_sub_steps(int steps) {
		sub_steps = std::max(1, steps);
	}

	void set_mass(float m) {
		m = std::max(0.1f, m);
		for (auto &p : particles) {
			p.mass = m;
		}
	}

	void set_spring_params(float k, float damp) {
		for (auto &s : springs) {
			s.k = k;
			s.damp = damp;
		}
	}

	// future trust
	// void add_particle(float x, float y, float z, float m, bool pin) {
	// 	particles.push_back(
	// 	{{x, y, z}, {x, y, z}, {0, 0, 0}, m, pin ? 1.0f : 0.0f});
	// }

	void create_cloth(float sx, float sy, float sz, int w, int h, float sep,
	                  float k, float damp) {
		particles.clear();
		springs.clear();

		for (int y = 0; y < h; ++y) {
			for (int x = 0; x < w; ++x) {
				bool is_anchor = (y == 0 && (x == 0 || x == w - 1));

				Particle p;
				p.pos = {sx + x * sep, sy + y * sep, sz + y * 0.5f};
				p.old_pos = p.pos;
				p.acc = {0, 0, 0};
				p.vel = {0, 0, 0};
				p.mass = 1.0f;
				p.is_pinned = is_anchor ? 1.0f : 0.0f;
				p.prev_dt = 1.0f / 60.0f;

				particles.push_back(p);
			}
		}

		for (int y = 0; y < h; ++y) {
			for (int x = 0; x < w; ++x) {
				int i = y * w + x;

				auto add_spring = [&](int p1, int p2, float len) {
					springs.push_back({p1, p2, len, k, damp});
				};

				if (x > 0)
					add_spring(i, i - 1, sep);
				if (y > 0)
					add_spring(i, i - w, sep);
				if (x > 0 && y > 0)
					add_spring(i, i - w - 1, std::sqrt(2.0f) * sep);
				if (x < w - 1 && y > 0)
					add_spring(i, i - w + 1, std::sqrt(2.0f) * sep);
			}
		}
		prime_velocity_verlet();
	}

	
	
	
	bool copy_state_from(const PhysicsWorld &other) {
		if (other.particles.size() != particles.size()) return false;
		particles = other.particles; 
		prime_velocity_verlet();
		return true;
	}

	auto get_p_ptr() const -> uintptr_t {
		return (uintptr_t)particles.data();
	}
	auto get_s_ptr() const -> uintptr_t {
		return (uintptr_t)springs.data();
	}
	auto get_p_count() const -> int {
		return particles.size();
	}
	auto get_s_count() const -> int {
		return springs.size();
	}

	bool is_pinned(int i) {
		if (i >= 0 && i < static_cast<int>(particles.size()))
			return particles[i].is_pinned > 0.5f;
		return false;
	}

private:
	
	void prime_velocity_verlet() {
		if (current_solver == SOLVER_VELOCITY_VERLET && !particles.empty()) {
			apply_forces();
			solve_springs();
		}
	}

	void apply_forces() {
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f) {
				p.acc = {0, 0, 0};
				continue;
			}
			p.acc = gravity + wind; 
		}
	}


	void solve_springs() {
		for (const auto &s : springs) {
			auto &p1 = particles[s.p1];
			auto &p2 = particles[s.p2];

			Vec3 delta = p1.pos - p2.pos;
			float len = delta.length();

			if (len < 0.0001f)
				continue;

			
			float spring_force = (len - s.rest_len) * s.k;

			Vec3 dir = delta * (1.0f / len);

			Vec3 v1 = p1.vel;
			Vec3 v2 = p2.vel;
			Vec3 rel_vel = v1 - v2;

			float vel_along_spring =
			    rel_vel.x * dir.x + rel_vel.y * dir.y + rel_vel.z * dir.z;

			float damp_force = vel_along_spring * s.damp;

			
			
			
			
			

			float total_f_mag = spring_force + damp_force;
			Vec3 total_force = dir * total_f_mag;

			if (p1.is_pinned < 0.5f)
				p1.acc = p1.acc - total_force * (1.0f / p1.mass);
			if (p2.is_pinned < 0.5f)
				p2.acc = p2.acc + total_force * (1.0f / p2.mass);
		}
	}


	void integrate_verlet(float dt) {
		const float dt_sq = dt * dt;
		const float drag = std::pow(global_damping, dt * 60.0f);
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f) continue;

			Vec3 temp_pos = p.pos;
			Vec3 vel_vec = (p.pos - p.old_pos) * drag;

			p.pos = p.pos + vel_vec + p.acc * dt_sq;
			p.old_pos = temp_pos;
			p.vel = (p.pos - p.old_pos) * (1.0f / dt);
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}

	void integrate_tc_verlet(float dt) {
		const float drag = std::pow(global_damping, dt * 60.0f);
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f) continue;

			float dt_prev = p.prev_dt < 1e-5f ? dt : p.prev_dt;
			Vec3 expansion = (p.pos - p.old_pos) * (dt / dt_prev) * drag;
			Vec3 new_pos = p.pos + expansion + p.acc * (dt * (dt + dt_prev) * 0.5f);

			p.old_pos = p.pos;
			p.pos = new_pos;
			p.vel = (p.pos - p.old_pos) * (1.0f / dt);
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}

	void integrate_velocity_verlet_pass1(float dt) {
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f)
				continue;

			p.vel = p.vel + p.acc * (dt * 0.5f);

			p.pos = p.pos + p.vel * dt;

			p.old_pos = p.pos;
		}
	}


	void integrate_velocity_verlet_pass2(float dt) {
		float drag = std::pow(global_damping, dt * 60.0f);
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f) continue;
			p.vel = (p.vel + p.acc * (dt * 0.5f)) * drag;
			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			
		}
	}

	
	
	void ensure_rk_scratch(size_t n) {
		for (auto *v : {&rk_x, &rk_v, &rk_k1x, &rk_k1v, &rk_k2x, &rk_k2v,
		                &rk_k3x, &rk_k3v, &rk_k4x, &rk_k4v})
			v->resize(n); 
	}

	void integrate_rk2(float dt) {
		const size_t n = particles.size();
		ensure_rk_scratch(n);

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos;
			rk_v[i] = particles[i].vel;
		}
		compute_acc(rk_x, rk_v, rk_k1v);
		for (size_t i = 0; i < n; ++i)
			rk_k1x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos + rk_k1x[i] * (dt * 0.5f);
			rk_v[i] = particles[i].vel + rk_k1v[i] * (dt * 0.5f);
		}
		compute_acc(rk_x, rk_v, rk_k2v);
		for (size_t i = 0; i < n; ++i)
			rk_k2x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		for (size_t i = 0; i < n; ++i) {
			auto &p = particles[i];
			if (p.is_pinned > 0.5f) continue;
			p.pos += rk_k2x[i] * dt;
			p.vel += rk_k2v[i] * dt;
			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}
	void integrate_rk4(float dt) {
		const size_t n = particles.size();
		ensure_rk_scratch(n);

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos;
			rk_v[i] = particles[i].vel;
		}
		compute_acc(rk_x, rk_v, rk_k1v);
		for (size_t i = 0; i < n; ++i)
			rk_k1x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos + rk_k1x[i] * (dt * 0.5f);
			rk_v[i] = particles[i].vel + rk_k1v[i] * (dt * 0.5f);
		}
		compute_acc(rk_x, rk_v, rk_k2v);
		for (size_t i = 0; i < n; ++i)
			rk_k2x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos + rk_k2x[i] * (dt * 0.5f);
			rk_v[i] = particles[i].vel + rk_k2v[i] * (dt * 0.5f);
		}
		compute_acc(rk_x, rk_v, rk_k3v);
		for (size_t i = 0; i < n; ++i)
			rk_k3x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		for (size_t i = 0; i < n; ++i) {
			rk_x[i] = particles[i].pos + rk_k3x[i] * dt;
			rk_v[i] = particles[i].vel + rk_k3v[i] * dt;
		}
		compute_acc(rk_x, rk_v, rk_k4v);
		for (size_t i = 0; i < n; ++i)
			rk_k4x[i] = (particles[i].is_pinned > 0.5f) ? Vec3{0, 0, 0} : rk_v[i];

		
		const float dt6 = dt / 6.0f;
		for (size_t i = 0; i < n; ++i) {
			auto &p = particles[i];
			if (p.is_pinned > 0.5f) continue;
			p.pos += (rk_k1x[i] + rk_k2x[i] * 2.0f + rk_k3x[i] * 2.0f + rk_k4x[i]) * dt6;
			p.vel += (rk_k1v[i] + rk_k2v[i] * 2.0f + rk_k3v[i] * 2.0f + rk_k4v[i]) * dt6;
			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}
	void integrate_implicit_euler(float dt) {
		const size_t n = particles.size();
		if (cg_b.size() != n) {
			cg_b.resize(n);
			cg_x.resize(n);
			cg_r.resize(n);
			cg_z.resize(n);
			cg_p.resize(n);
			cg_q.resize(n);
			cg_inv_diag.resize(n);
		}

		
		for (size_t i = 0; i < n; ++i) {
			const auto &p = particles[i];
			cg_x[i] = {0, 0, 0};
			if (p.is_pinned > 0.5f) {
				cg_b[i] = {0, 0, 0};
				cg_inv_diag[i] = {0, 0, 0};
			} else {
				cg_b[i] = p.acc * (p.mass * dt);
				cg_inv_diag[i] = {p.mass, p.mass, p.mass}; 
			}
		}

		
		imp_springs.clear();
		imp_springs.reserve(springs.size());
		const float dt_sq = dt * dt;

		for (const auto &s : springs) {
			const auto &p1 = particles[s.p1];
			const auto &p2 = particles[s.p2];

			Vec3 delta = p1.pos - p2.pos;
			float len = delta.length();
			if (len < 1e-4f) continue;

			Vec3 dir = delta * (1.0f / len);
			float w_perp = std::max(0.0f, 1.0f - s.rest_len / len); 
			float h2k = dt_sq * s.k;
			float c_perp = h2k * w_perp;
			float c_par = h2k + dt * s.damp - c_perp;

			imp_springs.push_back({s.p1, s.p2, dir, c_par, c_perp});

			
			Vec3 dv_rel = p1.vel - p2.vel;
			float v_proj = dv_rel.dot(dir);
			Vec3 qx_v = dir * (h2k * (1.0f - w_perp) * v_proj) + dv_rel * c_perp;

			if (p1.is_pinned < 0.5f) cg_b[s.p1] -= qx_v;
			if (p2.is_pinned < 0.5f) cg_b[s.p2] += qx_v;

			
			Vec3 d_add = {
				c_perp + c_par * dir.x * dir.x,
				c_perp + c_par * dir.y * dir.y,
				c_perp + c_par * dir.z * dir.z
			};
			if (p1.is_pinned < 0.5f) cg_inv_diag[s.p1] += d_add;
			if (p2.is_pinned < 0.5f) cg_inv_diag[s.p2] += d_add;
		}

		
		float delta_new = 0.0f;
		for (size_t i = 0; i < n; ++i) {
			if (particles[i].is_pinned > 0.5f) {
				cg_r[i] = cg_z[i] = cg_p[i] = {0, 0, 0};
				continue;
			}
			cg_inv_diag[i] = {
				1.0f / cg_inv_diag[i].x,
				1.0f / cg_inv_diag[i].y,
				1.0f / cg_inv_diag[i].z
			};
			cg_r[i] = cg_b[i];
			cg_z[i] = {
				cg_r[i].x * cg_inv_diag[i].x,
				cg_r[i].y * cg_inv_diag[i].y,
				cg_r[i].z * cg_inv_diag[i].z
			};
			cg_p[i] = cg_z[i];
			delta_new += cg_r[i].dot(cg_z[i]);
		}

		const float delta_0 = delta_new;
		const float eps_sq = 1e-6f;
		constexpr int max_iters = 30;

		
		for (int iter = 0; iter < max_iters && delta_new > eps_sq * delta_0 && delta_new > 1e-12f; ++iter) {
			
			for (size_t i = 0; i < n; ++i) {
				if (particles[i].is_pinned > 0.5f) {
					cg_q[i] = {0, 0, 0};
				} else {
					cg_q[i] = cg_p[i] * particles[i].mass;
				}
			}
			for (const auto &s : imp_springs) {
				Vec3 u = cg_p[s.p1] - cg_p[s.p2];
				float proj = u.dot(s.dir);
				Vec3 f = s.dir * (s.c_par * proj) + u * s.c_perp;

				if (particles[s.p1].is_pinned < 0.5f) cg_q[s.p1] += f;
				if (particles[s.p2].is_pinned < 0.5f) cg_q[s.p2] -= f;
			}

			float p_dot_q = 0.0f;
			for (size_t i = 0; i < n; ++i) {
				p_dot_q += cg_p[i].dot(cg_q[i]);
			}
			if (p_dot_q < 1e-12f) break;

			float alpha = delta_new / p_dot_q;
			float delta_next = 0.0f;

			for (size_t i = 0; i < n; ++i) {
				if (particles[i].is_pinned > 0.5f) continue;

				cg_x[i] += cg_p[i] * alpha;
				cg_r[i] -= cg_q[i] * alpha;
				cg_z[i] = {
					cg_r[i].x * cg_inv_diag[i].x,
					cg_r[i].y * cg_inv_diag[i].y,
					cg_r[i].z * cg_inv_diag[i].z
				};
				delta_next += cg_r[i].dot(cg_z[i]);
			}

			float beta = delta_next / delta_new;
			for (size_t i = 0; i < n; ++i) {
				if (particles[i].is_pinned > 0.5f) continue;
				cg_p[i] = cg_z[i] + cg_p[i] * beta;
			}
			delta_new = delta_next;
		}

		float drag = std::pow(global_damping, dt * 60.0f);
		for (size_t i = 0; i < n; ++i) {
			auto &p = particles[i];
			if (p.is_pinned > 0.5f) continue;

			p.vel = (p.vel + cg_x[i]) * drag;
			p.pos = p.pos + p.vel * dt;
			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}

	void integrate_explicit_euler(float dt) {
		const float drag = std::pow(global_damping, dt * 60.0f);
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f)
				continue;

			p.pos = p.pos + p.vel * dt;
			p.vel = p.vel + p.acc * dt;
			p.vel = p.vel * drag;

			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}

	void integrate_symplectic_euler(float dt) {
		const float drag = std::pow(global_damping, dt * 60.0f);
		for (auto &p : particles) {
			if (p.is_pinned > 0.5f) continue;

			p.vel = (p.vel + p.acc * dt) * drag;
			p.pos = p.pos + p.vel * dt;

			p.old_pos = p.pos - p.vel * dt;
			p.prev_dt = dt;
			p.acc = {0, 0, 0};
		}
	}

	// void solve_constraints(float dt) {
	// 	for (auto &p : particles) {
	// 		if (p.pos.y < floor_y) {
	// 			p.pos.y = floor_y;
	// 			if (p.vel.y < 0.0f) {
	// 				p.vel.y = 0.0f;
	// 				p.vel.x *= 0.9f;
	// 				p.vel.z *= 0.9f;
	// 			}
	// 			p.old_pos = p.pos - p.vel * dt;
	// 		}
	// 	}
	// }
};

EMSCRIPTEN_BINDINGS(my_module) {
	emscripten::class_<PhysicsWorld>("PhysicsWorld")
	.constructor()
	.function("update", &PhysicsWorld::update)
	.function("createCloth", &PhysicsWorld::create_cloth)
	.function("setSolver", &PhysicsWorld::set_solver)
	.function("isPinned", &PhysicsWorld::is_pinned)
	.function("getPPtr", &PhysicsWorld::get_p_ptr)
	.function("getSPtr", &PhysicsWorld::get_s_ptr)
	.function("getPCount", &PhysicsWorld::get_p_count)
	.function("getSCount", &PhysicsWorld::get_s_count)
	.function("setParticlePos", &PhysicsWorld::set_particle_pos)
	.function("setGravity", &PhysicsWorld::set_gravity)
	.function("setWind", &PhysicsWorld::set_wind)
	.function("setDamping", &PhysicsWorld::set_damping)
	.function("setSubSteps", &PhysicsWorld::set_sub_steps)
	.function("setSpringParams", &PhysicsWorld::set_spring_params)
	.function("setPinned", &PhysicsWorld::set_pinned)
	.function("setMass", &PhysicsWorld::set_mass)
	.function("set_use_ticks", &PhysicsWorld::set_use_ticks)
	.function("setSimDt", &PhysicsWorld::set_sim_dt)
	.function("step", &PhysicsWorld::step)
	.function("copyStateFrom", &PhysicsWorld::copy_state_from);
}