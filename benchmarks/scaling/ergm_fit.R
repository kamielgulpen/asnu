# Fit an ERGM with the same information ASNU uses plus clustering:
#   edges + nodemix(group) (the contact matrix) + gwesp(decay, fixed) (triangles)
# then simulate one network from the fit.
#
# Usage: Rscript ergm_fit.R edges.csv groups.csv out.json decay seed maxit
# Prints nothing on success; writes timings, convergence and fit quality.

suppressMessages({
  library(network)
  library(ergm)
})

args <- commandArgs(trailingOnly = TRUE)
edges_path <- args[1]; groups_path <- args[2]; out_path <- args[3]
decay <- as.numeric(args[4]); seed <- as.integer(args[5]); maxit <- as.integer(args[6])

g <- read.csv(groups_path)                 # columns: node (0-based), group
e <- read.csv(edges_path)                  # columns: u, v (0-based)
N <- nrow(g)
net <- network.initialize(N, directed = FALSE)
net <- add.edges(net, e$u + 1, e$v + 1)
set.vertex.attribute(net, "group", as.character(g$group))

form <- net ~ edges + nodemix("group", levels2 = -1) + gwesp(decay, fixed = TRUE)
obs <- summary(form)

t0 <- proc.time()[["elapsed"]]
fit <- tryCatch(
  ergm(form, control = control.ergm(seed = seed, MCMLE.maxit = maxit)),
  error = function(err) err)
fit_seconds <- proc.time()[["elapsed"]] - t0

res <- list(N = N, edges = nrow(e), fit_seconds = fit_seconds,
            n_terms = length(obs), ergm_version = as.character(packageVersion("ergm")))

if (inherits(fit, "error")) {
  res$status <- "error"
  res$message <- conditionMessage(fit)
} else {
  # ergm >= 4 records whether the MCMLE iterations converged
  conv <- if (!is.null(fit$failure)) !isTRUE(fit$failure) else NA
  res$status <- "fitted"
  res$mcmle_converged <- conv
  res$mcmle_iterations <- fit$iterations
  t1 <- proc.time()[["elapsed"]]
  sim <- simulate(fit, nsim = 1, seed = seed)
  res$simulate_seconds <- proc.time()[["elapsed"]] - t1
  s_sim <- summary(update(form, sim ~ .))
  # relative error on the edge and mixing statistics, and on triangles
  mix <- grepl("^edges$|^mix", names(obs))
  res$mixing_rel_l1 <- sum(abs(s_sim[mix] - obs[mix])) / sum(abs(obs[mix]))
  res$gwesp_obs <- unname(obs[!mix])
  res$gwesp_sim <- unname(s_sim[!mix])
  res$edges_sim <- network.edgecount(sim)
}

writeLines(paste0("{", paste(sprintf('"%s": %s', names(res), sapply(res, function(x) {
  if (is.character(x)) sprintf('"%s"', gsub('"', "'", x))
  else if (is.logical(x) && is.na(x)) "null"
  else if (is.logical(x)) tolower(as.character(x))
  else format(x, digits = 10)
})), collapse = ", "), "}"), out_path)
