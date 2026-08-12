#pragma once

#include <utils/types.hh>
#include <string>
#include <cmath>

#include <utils/gg_utils.hh>

namespace fb::utils
{

  // ADL-friendly (`using std::sqrt; sqrt(x)` instead of `std::sqrt(x)`) so this also
  // works with an AD scalar type (e.g. autodiff::var) that overloads sqrt/pow via ADL
  // instead of specializing std:: -- see fbga/fb2d.hh.
  template<typename T>
  T eval_v(const T& S, const T& A, const T& V0) {
    using std::pow;
    using std::sqrt;
    return sqrt(static_cast<T>(2) * A * S + pow(V0, 2));
  }

  template<typename T>
  T eval_v2(const T& S, const T& A, const T& V0) {
    using std::pow;
    return static_cast<T>(2) * A * S + pow(V0, 2);
  }

  // Segment<T> is templated on the scalar type T so it can run with a plain `real`
  // (double) as well as with an AD scalar type (e.g. autodiff::var) -- see fbga/fb2d.hh.
  template <class T>
  class Segment
  {
  private:
    T m_s0{0};
    T m_s1{0};
    T m_v0{0};
    T m_a{0};
    T m_L{0};
    T m_k0{0};
    T m_k1{0};
    T m_T{-1.0}; // Total time
    T m_T0{-1.0}; // Total time
    T m_T1{-1.0}; // Total time
    SegmentType m_type{SegmentType::UNKNOWN};
  public:
    // constructors
    Segment() = default;
    //
    Segment(const T L, const T v0, const T k0, const T k1)
    : m_s1(L), m_v0(v0), m_L(L), m_k0(k0), m_k1(k1) {}
    //
    Segment(const T s0, const T L, const T v0, const T k0, const T k1)
    : m_s0(s0), m_s1(s0 + L), m_v0(v0), m_L(L), m_k0(k0), m_k1(k1) {}
    // setters
    void set_s0(const T s0){ this->m_s0 = s0; }
    void set_s1(const T s1){ this->m_s1 = s1; }
    void set_a(const T a){ this->m_a = a; }
    void set_v0(const T v0){ this->m_v0 = v0; }
    void set_L(const T L){ this->m_L = L; }
    void set_k0(const T k0){ this->m_k0 = k0; }
    void set_k1(const T k1){ this->m_k1 = k1; }
    void set_type(const SegmentType &type){ this->m_type = type; }
    // getters
    [[nodiscard]] T s0() const { return this->m_s0; }
    [[nodiscard]] T s1() const { return this->m_s1; }
    [[nodiscard]] T v0() const { return this->m_v0; }
    [[nodiscard]] T a() const { return this->m_a; }
    [[nodiscard]] T L() const { return this->m_L; }
    [[nodiscard]] T k0() const { return this->m_k0; }
    [[nodiscard]] T k1() const { return this->m_k1; }
    [[nodiscard]] SegmentType type() const { return this->m_type; }
    [[nodiscard]] T V(const T s) const { return eval_v(s, this->m_a, this->m_v0); }
    // evaluate v at L (final velocity)
    [[nodiscard]] T VF() const { return eval_v(this->m_L, this->m_a, this->m_v0); }
    // evaluate v (final) given a (forward propagation)
    [[nodiscard]] T VA(const T a) const { return eval_v(this->m_L, a, this->m_v0); }
    // evaluate v (initial) given b and vf (backward propagation)
    [[nodiscard]] T VB(const T b, const T vf) const
    {
      using std::pow;
      using std::sqrt;
      return sqrt(static_cast<T>(-2)*b*this->m_L+pow(vf,2));
    }
    // evaluate t at s
    [[nodiscard]] T t(const T s) const { return static_cast<T>(2)*s / (this->m_v0 + eval_v(s,this->m_a,this->m_v0)); }
    // evaluate Total time
    [[nodiscard]] T T_() const { return static_cast<T>(2)*this->m_L / (this->m_v0 + eval_v(this->m_L,this->m_a,this->m_v0)); }
    // evaluate curvature at s
    [[nodiscard]] T K(const T s) const { return this->m_k0 + s*(this->m_k1-this->m_k0)/this->m_L; }
    // evaluate lateral acceleration at s (ay = k*v^2)
    [[nodiscard]] T AY(const T s) const
    {
      using std::pow;
      return this->K(s)*pow(this->V(s),2);
    }
    // evaluate lateral acceleration at s (constant)
    [[nodiscard]] T AX(const T /*s*/) const { return this->m_a; }
    // evaluate lateral acceleration at final point (forward)
    [[nodiscard]] T AYA(const T a) const
    {
      using std::pow;
      return this->m_k1 * pow(this->VA(a),2);
    }
    // evaluate lateral acceleration at initial point (backward)
    [[nodiscard]] T AYB(const T b, const T vf) const
    {
      using std::pow;
      return this->m_k0 * pow(this->VB(b,vf),2);
    }
    // retrieve initial lateral acceleration
    [[nodiscard]] T AY0() const
    {
      using std::pow;
      return this->m_k0 * pow(this->m_v0,2);
    }
    // retrieve final lateral acceleration
    [[nodiscard]] T AYF() const
    {
      using std::pow;
      return this->m_k1 * pow(this->VF(),2);
    }
    // eval t (generic)
    static T eval_t(const T s, const T a, const T v0) { return static_cast<T>(2)*s / (v0 + eval_v(s,a,v0)); }
    [[nodiscard]] T S(const T t_tot) const
    {
      T const t = t_tot - this->m_T0;
      return static_cast<T>(0.5)*this->m_a*t*t + this->m_v0*t + this->m_s0;
    }
    void set_T0(const T T0) { this->m_T0 = T0; }
    void set_T1(const T T1) { this->m_T1 = T1;}
    void set_T (const T total_time) { this->m_T = total_time; }
    void set_times(const T T0)
    {
      T const total = this->T_();
      this->set_T0(T0);
      this->set_T1(T0 + total);
      this->set_T(total);
    }
    [[nodiscard]] T getT() const { return this->m_T; }
    [[nodiscard]] T getT0() const { return this->m_T0; }
    [[nodiscard]] T getT1() const { return this->m_T1; }

  };

}
