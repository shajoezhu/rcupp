#include <Rcpp.h>
#include <R_ext/Rdynload.h>
#include "rcupp_internal.h"
#include "rcupp_api.h"
#include "rcupp_session.h"
#include "rcupp_ctx.h"

/*
 * The ONLY file containing [[Rcpp::export]] attributes. It is compiled by g++
 * in BOTH build modes and is CUDA-free; it just calls the shared C ABI, whose
 * implementation is chosen at link time by configure (see Makevars.in).
 *
 * Do NOT add [[Rcpp::export]] to cpu_stub.cpp, gpu_ops.cu,
 * lasso_fista_cuda.cu, rcupp_api_*.{cu,cpp} or rcupp_session_*.{cu,cpp}:
 * compileAttributes() scans .cpp/.h but not .cu/.cuh, and duplicate attributes
 * would generate duplicate wrappers and break the build.
 */

// [[Rcpp::export]]
Rcpp::List lasso_fista_cpp(Rcpp::NumericMatrix X, Rcpp::NumericVector y,
                           double lambda, int max_iter, double tol) {
  const int n = X.nrow();
  const int p = X.ncol();

  Rcpp::NumericVector beta(p);
  int iters = 0;
  int converged = 0;
  double obj = 0.0;

  const int rc = rcupp_lasso_fista(X.begin(), y.begin(), n, p, lambda,
                                   max_iter, tol,
                                   beta.begin(), &iters, &obj, &converged);
  if (rc != 0) {
    Rcpp::stop("rcupp_lasso_fista failed (code %d)", rc);
  }

  return Rcpp::List::create(
      Rcpp::Named("beta")       = beta,
      Rcpp::Named("iterations") = iters,
      Rcpp::Named("objective")  = obj,
      Rcpp::Named("converged")  = (bool)converged,
      Rcpp::Named("cuda")       = (bool)rcupp_cuda_available());
}

// [[Rcpp::export]]
bool cuda_available_cpp() {
  return (bool)rcupp_cuda_available();
}

/* ---- Diagnostic / profiling R wrappers (backend-agnostic) ----------------
 * Thin .Call wrappers over the plain-C ABI, exactly like cuda_available_cpp().
 * The CUDA build returns real values; the CPU shim returns the documented
 * sentinels (-1.0 / status 1). The R layer (R/diagnostics.R) converts those
 * to NA/FALSE. This file stays CUDA-free and is compiled by g++ in both builds.
 * ------------------------------------------------------------------------- */

// [[Rcpp::export]]
Rcpp::List device_mem_info_cpp() {
  double free_bytes = -1.0, total_bytes = -1.0;
  const int status = rcupp_device_mem_info(&free_bytes, &total_bytes);
  return Rcpp::List::create(
      Rcpp::Named("status")      = status,
      Rcpp::Named("free_bytes")  = free_bytes,
      Rcpp::Named("total_bytes") = total_bytes);
}

// [[Rcpp::export]]
int device_tic_cpp() {
  return rcupp_device_tic();
}

// [[Rcpp::export]]
double device_toc_cpp() {
  return rcupp_device_toc();
}

/* ---------------------------------------------------------------------------
 * P1 session API: an opaque void* handle (from rcupp_session_create) is stored
 * in a raw EXTPTRSXP with a C finalizer that calls rcupp_session_destroy at GC.
 * The (n, p) shape is cached on the pointer via Rf_setAttrib() in
 * session_set_data_cpp so session_fit_cpp can size beta_out[p]. All C ABI
 * interaction stays behind plain-C declarations in rcupp_session.h; this file
 * remains CUDA-free.
 * ------------------------------------------------------------------------- */

static void rcupp_session_finalizer(SEXP s) {
  void* h = R_ExternalPtrAddr(s);
  if (h != NULL) {
    rcupp_session_destroy(h);
    R_ClearExternalPtr(s);
  }
}

static SEXP rcupp_check_session(SEXP s) {
  if (TYPEOF(s) != EXTPTRSXP) {
    Rcpp::stop("'session' is not a valid rcupp session (external pointer)");
  }
  void* h = R_ExternalPtrAddr(s);
  if (h == NULL) {
    Rcpp::stop("this rcupp session has already been destroyed");
  }
  return s;
}

// [[Rcpp::export]]
SEXP session_create_cpp() {
  void* h = rcupp_session_create();
  if (h == NULL) Rcpp::stop("rcupp: failed to create a session");
  SEXP s = PROTECT(R_MakeExternalPtr(h, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(s, rcupp_session_finalizer, TRUE);
  Rf_setAttrib(s, R_ClassSymbol, Rf_mkString("rcupp_session"));
  UNPROTECT(1);
  return s;
}

// [[Rcpp::export]]
void session_set_data_cpp(SEXP s, Rcpp::NumericMatrix X, Rcpp::NumericVector y) {
  rcupp_check_session(s);
  void* h = R_ExternalPtrAddr(s);
  const int rc = rcupp_session_set_data(h, X.begin(), y.begin(),
                                        X.nrow(), X.ncol());
  if (rc != 0) Rcpp::stop("rcupp_session_set_data failed (code %d)", rc);
  /* Cache the shape on the pointer for session_fit_cpp (in-place, persistent). */
  Rf_setAttrib(s, Rf_install("rcupp_n"), Rf_ScalarInteger(X.nrow()));
  Rf_setAttrib(s, Rf_install("rcupp_p"), Rf_ScalarInteger(X.ncol()));
}

// [[Rcpp::export]]
Rcpp::List session_fit_cpp(SEXP s, double lambda, int warm_start,
                           int max_iter, double tol) {
  rcupp_check_session(s);
  void* h = R_ExternalPtrAddr(s);
  const int p = Rf_asInteger(Rf_getAttrib(s, Rf_install("rcupp_p")));
  if (p <= 0) {
    Rcpp::stop("session has no data; call session_set_data() first");
  }

  Rcpp::NumericVector beta(p);
  int iters = 0;
  int converged = 0;
  double obj = 0.0;
  const int rc = rcupp_session_fit(h, lambda, warm_start, max_iter, tol,
                                    beta.begin(), &iters, &obj, &converged);
  if (rc != 0) Rcpp::stop("rcupp_session_fit failed (code %d)", rc);

  return Rcpp::List::create(
      Rcpp::Named("beta")       = beta,
      Rcpp::Named("iterations") = iters,
      Rcpp::Named("objective")  = obj,
      Rcpp::Named("converged")  = (bool)converged,
      Rcpp::Named("cuda")       = (bool)rcupp_cuda_available());
}

// [[Rcpp::export]]
void session_destroy_cpp(SEXP s) {
  if (TYPEOF(s) != EXTPTRSXP) return;
  void* h = R_ExternalPtrAddr(s);
  if (h != NULL) {
    rcupp_session_destroy(h);
    R_ClearExternalPtr(s);
  }
}

/* ---------------------------------------------------------------------------
 * Generic device-context XPtr (Part A): an opaque void* from rcupp_ctx_create
 * lives in an EXTPTRSXP with a finalizer that calls rcupp_ctx_destroy at GC --
 * the same pattern as the P1 session above. This gives downstream packages a
 * way to hold ONE rcupp_ctx across several .Call()s, amortising cublasCreate /
 * cudaMalloc over repeated fits. rcupp itself gains NO algorithm and NO new C
 * ABI callable: downstream takes R_ExternalPtrAddr() and invokes the existing
 * rcupp_ctx_* / rcupp_buf_* / rcupp_d_* C ABI from inst/include/rcupp.h. Only
 * these 3 R-level wrappers are added; rcupp_ctx_abi() stays 1.
 * ------------------------------------------------------------------------- */

static void rcupp_ctx_finalizer(SEXP s) {
  void* h = R_ExternalPtrAddr(s);
  if (h != NULL) {
    rcupp_ctx_destroy(h);
    R_ClearExternalPtr(s);
  }
}

static SEXP rcupp_check_ctx(SEXP s) {
  if (TYPEOF(s) != EXTPTRSXP) {
    Rcpp::stop("'ctx' is not a valid rcupp device context (external pointer)");
  }
  void* h = R_ExternalPtrAddr(s);
  if (h == NULL) {
    Rcpp::stop("this rcupp device context has already been destroyed");
  }
  return s;
}

// [[Rcpp::export]]
SEXP ctx_create_cpp() {
  void* h = rcupp_ctx_create();
  if (h == NULL) Rcpp::stop("rcupp: failed to create a device context");
  SEXP s = PROTECT(R_MakeExternalPtr(h, R_NilValue, R_NilValue));
  R_RegisterCFinalizerEx(s, rcupp_ctx_finalizer, TRUE);
  Rf_setAttrib(s, R_ClassSymbol, Rf_mkString("rcupp_ctx"));
  UNPROTECT(1);
  return s;
}

// [[Rcpp::export]]
void ctx_destroy_cpp(SEXP s) {
  if (TYPEOF(s) != EXTPTRSXP) return;
  void* h = R_ExternalPtrAddr(s);
  if (h != NULL) {
    rcupp_ctx_destroy(h);
    R_ClearExternalPtr(s);
  }
}

// [[Rcpp::export]]
int ctx_abi_cpp() {
  return rcupp_ctx_abi();
}

/* Release the process-global one-shot pool AND the diagnostic event pair at
 * unload (see .onUnload in zzz.R). Both are idempotent / no-ops on the CPU
 * shim. Order matters only in that both must run before the CUDA context and
 * DLL go away. */
// [[Rcpp::export]]
void pool_shutdown_cpp() {
  rcupp_diag_shutdown();
  rcupp_pool_shutdown();
}

/*
 * Publish the fixed-operator + session C ABI to downstream packages via
 * R_RegisterCCallable(). [[Rcpp::init]] makes compileAttributes() inject a call
 * to this function into the generated R_init_rcupp(DllInfo*) in
 * RcppExports.cpp, so registration happens at DLL load -- before any
 * R_GetCCallable() lookup from a LinkingTo: rcupp package.
 *
 * NOTE: compileAttributes() is NOT run by any build/install/check step, so
 * after editing the attributes the generated RcppExports.cpp / RcppExports.R
 * MUST be regenerated (Rcpp::compileAttributes()) and kept in the tree.
 */
// [[Rcpp::init]]
void rcupp_init_ccallables(DllInfo* dll) {
  R_RegisterCCallable("rcupp", "rcupp_cuda_available",
                      (DL_FUNC) &rcupp_cuda_available);
  R_RegisterCCallable("rcupp", "rcupp_gemv",
                      (DL_FUNC) &rcupp_gemv);
  R_RegisterCCallable("rcupp", "rcupp_gemv_t",
                      (DL_FUNC) &rcupp_gemv_t);
  R_RegisterCCallable("rcupp", "rcupp_axpy",
                      (DL_FUNC) &rcupp_axpy);
  R_RegisterCCallable("rcupp", "rcupp_scal",
                      (DL_FUNC) &rcupp_scal);
  R_RegisterCCallable("rcupp", "rcupp_dot",
                      (DL_FUNC) &rcupp_dot);
  R_RegisterCCallable("rcupp", "rcupp_nrm2",
                      (DL_FUNC) &rcupp_nrm2);
  R_RegisterCCallable("rcupp", "rcupp_soft_threshold",
                      (DL_FUNC) &rcupp_soft_threshold);

  /* Diagnostic / profiling primitives (ABI stays 1; additive). Published so
   * LinkingTo: rcupp packages can profile their own C++ solver loops too. The
   * lifecycle helper rcupp_diag_shutdown is deliberately NOT registered. */
  R_RegisterCCallable("rcupp", "rcupp_device_mem_info",
                      (DL_FUNC) &rcupp_device_mem_info);
  R_RegisterCCallable("rcupp", "rcupp_device_tic",
                      (DL_FUNC) &rcupp_device_tic);
  R_RegisterCCallable("rcupp", "rcupp_device_toc",
                      (DL_FUNC) &rcupp_device_toc);

  R_RegisterCCallable("rcupp", "rcupp_session_create",
                      (DL_FUNC) &rcupp_session_create);
  R_RegisterCCallable("rcupp", "rcupp_session_set_data",
                      (DL_FUNC) &rcupp_session_set_data);
  R_RegisterCCallable("rcupp", "rcupp_session_fit",
                      (DL_FUNC) &rcupp_session_fit);
  R_RegisterCCallable("rcupp", "rcupp_session_destroy",
                      (DL_FUNC) &rcupp_session_destroy);

  /* Phase 0: generic device-context C ABI (inst/include/rcupp.h §4).
   * No [[Rcpp::export]] is added for these; they are C++-callable only,
   * resolved by downstream packages via R_GetCCallable(). */
  R_RegisterCCallable("rcupp", "rcupp_ctx_abi",            (DL_FUNC) &rcupp_ctx_abi);
  R_RegisterCCallable("rcupp", "rcupp_ctx_create",         (DL_FUNC) &rcupp_ctx_create);
  R_RegisterCCallable("rcupp", "rcupp_ctx_destroy",        (DL_FUNC) &rcupp_ctx_destroy);
  R_RegisterCCallable("rcupp", "rcupp_ctx_sync",           (DL_FUNC) &rcupp_ctx_sync);
  R_RegisterCCallable("rcupp", "rcupp_buf_alloc",          (DL_FUNC) &rcupp_buf_alloc);
  R_RegisterCCallable("rcupp", "rcupp_buf_free",           (DL_FUNC) &rcupp_buf_free);
  R_RegisterCCallable("rcupp", "rcupp_buf_upload",         (DL_FUNC) &rcupp_buf_upload);
  R_RegisterCCallable("rcupp", "rcupp_buf_download",       (DL_FUNC) &rcupp_buf_download);
  R_RegisterCCallable("rcupp", "rcupp_buf_fill",           (DL_FUNC) &rcupp_buf_fill);
  R_RegisterCCallable("rcupp", "rcupp_d_gemv",             (DL_FUNC) &rcupp_d_gemv);
  R_RegisterCCallable("rcupp", "rcupp_d_gemv_t",           (DL_FUNC) &rcupp_d_gemv_t);
  R_RegisterCCallable("rcupp", "rcupp_d_axpy",             (DL_FUNC) &rcupp_d_axpy);
  R_RegisterCCallable("rcupp", "rcupp_d_scal",             (DL_FUNC) &rcupp_d_scal);
  R_RegisterCCallable("rcupp", "rcupp_d_copy",             (DL_FUNC) &rcupp_d_copy);
  R_RegisterCCallable("rcupp", "rcupp_d_ger",              (DL_FUNC) &rcupp_d_ger);
  R_RegisterCCallable("rcupp", "rcupp_d_soft_threshold",   (DL_FUNC) &rcupp_d_soft_threshold);
  R_RegisterCCallable("rcupp", "rcupp_d_dot",              (DL_FUNC) &rcupp_d_dot);
  R_RegisterCCallable("rcupp", "rcupp_d_nrm2",             (DL_FUNC) &rcupp_d_nrm2);

  /* B-stage additive parts (ABI still 1): device-side row gather + syrk +
   * Cholesky factor/solve. No [[Rcpp::export]]; C++-callable only, resolved
   * downstream via R_GetCCallable(). */
  R_RegisterCCallable("rcupp", "rcupp_d_gather_rows",      (DL_FUNC) &rcupp_d_gather_rows);
  R_RegisterCCallable("rcupp", "rcupp_d_syrk",             (DL_FUNC) &rcupp_d_syrk);
  R_RegisterCCallable("rcupp", "rcupp_d_potrf",            (DL_FUNC) &rcupp_d_potrf);
  R_RegisterCCallable("rcupp", "rcupp_d_potrs",            (DL_FUNC) &rcupp_d_potrs);

  /* Reserved / level-2 parts (ABI still 1): gemm / gesvd (level-1 BLAS/
   * LAPACK-style) and cg_solve / prox_grad_step (level-2 composites). No
   * [[Rcpp::export]]; C++-callable only, resolved downstream via
   * R_GetCCallable(). */
  R_RegisterCCallable("rcupp", "rcupp_d_gemm",             (DL_FUNC) &rcupp_d_gemm);
  R_RegisterCCallable("rcupp", "rcupp_d_gesvd",            (DL_FUNC) &rcupp_d_gesvd);
  R_RegisterCCallable("rcupp", "rcupp_d_cg_solve",         (DL_FUNC) &rcupp_d_cg_solve);
  R_RegisterCCallable("rcupp", "rcupp_d_prox_grad_step",   (DL_FUNC) &rcupp_d_prox_grad_step);
}
