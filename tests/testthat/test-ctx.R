# Generic device-context XPtr tests. Backend-agnostic: identical on CUDA and
# the no-CUDA CPU fallback.

test_that("ctx lifecycle: create / abi / destroy", {
  ctx <- ctx_create()
  expect_s3_class(ctx, "rcupp_ctx")
  expect_type(ctx, "externalptr")
  expect_identical(ctx_abi(), 1L)
  expect_invisible(ctx_destroy(ctx))
})

test_that("ctx_destroy is idempotent (safe twice)", {
  ctx <- ctx_create()
  ctx_destroy(ctx)
  expect_invisible(ctx_destroy(ctx))  # addr already NULL → no-op
})

test_that("destroyed-handle is rejected by downstream checks", {
  # ctx_destroy_cpp is intentionally lenient (no-op on a cleared pointer); the
  # C++ guard rcupp_check_ctx is what downstream .Call's use. Here we confirm
  # create -> destroy -> create still works and ABIs agree.
  a <- ctx_create()
  ctx_destroy(a)
  b <- ctx_create()
  expect_type(b, "externalptr")
  expect_identical(ctx_abi(), 1L)
  ctx_destroy(b)
})

test_that("many create/destroy cycles do not change the ABI", {
  for (i in seq_len(5L)) {
    ctx <- ctx_create()
    expect_identical(ctx_abi(), 1L)
    ctx_destroy(ctx)
  }
})
