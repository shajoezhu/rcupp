#' Generic device context (persistent GPU buffers across calls)
#'
#' A device context owns a cuBLAS handle (in a CUDA build) and a registry of
#' device-resident buffers. Unlike [lasso_session()], it contains NO algorithm:
#' it is a generic substrate. Downstream packages written with
#' \code{LinkingTo: rcupp} hold one context across several native calls and
#' compose their own solver from the \code{rcupp_d_*} operators (see
#' \code{vignette("linking-to-rcupp")}). This amortizes the fixed device setup
#' (\code{cublasCreate}, \code{cudaMalloc}) over repeated fits.
#'
#' The external pointer returned by [ctx_create()] has a finalizer that frees
#' the context at garbage-collection time; [ctx_destroy()] frees it immediately.
#' Destroying is idempotent (safe to call twice or after garbage collection).
#'
#' @param ctx An object returned by [ctx_create()].
#' @return [ctx_create()] returns an external pointer of class
#'   \code{"rcupp_ctx"}.
#'   [ctx_abi()] returns the integer device-context ABI version (currently 1).
#'   [ctx_destroy()] returns \code{invisible(NULL)}.
#'
#' @examples
#' ctx <- ctx_create()
#' ctx_abi()
#' ctx_destroy(ctx)
#'
#' @name ctx
NULL

#' @rdname ctx
#' @export
ctx_create <- function() {
  ctx_create_cpp()
}

#' @rdname ctx
#' @export
ctx_destroy <- function(ctx) {
  ctx_destroy_cpp(ctx)
  invisible(NULL)
}

#' @rdname ctx
#' @export
ctx_abi <- function() {
  ctx_abi_cpp()
}
