# C5.0 (package C50), conditional inference trees (partykit) and MARS (earth) with an upper limit on the number of rules.
# usage: Rscript comparison_methods.R <split folder> <prediction folder> <worker> <workers>
suppressMessages({library(C50); library(partykit); library(earth)})
a <- commandArgs(TRUE); IN <- a[1]; OUT <- a[2]; w <- as.integer(a[3]); nw <- as.integer(a[4])
RULES <- c(4, 8, 16)
files <- sort(list.files(IN, pattern = "\\.bin$")); files <- files[(seq_along(files) - 1) %% nw == w]

auc <- function(y, p) { r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
r2 <- function(y, p) 1 - mean((y - p)^2) / mean((y - mean(y))^2)

rd <- function(f) { z <- file(f, "rb"); h <- readBin(z, "integer", 4, 4); n <- h[1]; m <- h[2]; d <- h[3]
  X <- matrix(readBin(z, "double", n * d), n, d); y <- readBin(z, "double", n); Z <- matrix(readBin(z, "double", m * d), m, d); f <- readBin(z, "integer", n, 4); close(z)
  colnames(X) <- colnames(Z) <- paste0("v", 1:d); list(X = as.data.frame(X), y = y, Z = as.data.frame(Z), f = f, cls = h[4] == 1) }

# each function returns, for every limit, list(size = number of rules, pred = function(Z))
fit_c50 <- function(X, y, s) { m <- C5.0(X, factor(y, levels = c(0, 1)), control = C5.0Control(fuzzyThreshold = s$fz, CF = s$cf, minCases = s$mc, winnow = FALSE))
  lapply(RULES, function(B) list(size = max(m$size) - 1, pred = function(Z) predict(m, Z, type = "prob")[, "1"])) }
prune_to <- function(t, B) { repeat { ids <- nodeids(t); ter <- nodeids(t, terminal = TRUE); inn <- setdiff(ids, ter); e <- length(inn) - B; if (e <= 0) return(t)
    kids <- lapply(inn, function(i) sapply(kids_node(nodeapply(t, i)[[1]]), id_node)); last <- inn[sapply(kids, function(k) all(k %in% ter))]
    p <- sapply(last, function(i) { v <- nodeapply(t, i, info_node)[[1]]$p.value; if (is.null(v) || is.na(v)) 1 else v }); t <- nodeprune(t, last[order(-p)][1:max(1, min(e, ceiling(length(last) / 3)))]) } }
fit_ctree <- function(X, y, s) { D <- cbind(X, .y = y); t <- ctree(.y ~ ., D, control = ctree_control(alpha = s$al, minbucket = s$mb, minsplit = 2 * s$mb, maxdepth = 7)); o <- list()
  for (i in length(RULES):1) { t <- prune_to(t, RULES[i]); o[[i]] <- local({ u <- t; list(size = 0, pred = function(Z) as.numeric(predict(u, Z, type = "response"))) }) }; o }
fit_mars <- function(X, y, s) lapply(RULES, function(B) { m <- if (s$cls) earth(X, y, degree = s$dg, nprune = B + 1, nk = 41, penalty = s$pen, glm = list(family = binomial)) else earth(X, y, degree = s$dg, nprune = B + 1, nk = 41, penalty = s$pen)
  list(size = 0, pred = function(Z) as.numeric(predict(m, Z, type = "response"))) })

# five-fold cross-validation; models above the limit take no part
tune <- function(fit, grid, D) { sc <- if (D$cls) auc else r2; nb <- length(RULES); S <- matrix(0, length(grid), nb)
  for (i in seq_along(grid)) for (k in 0:4) { if (all(!is.finite(S[i, ]))) break; a <- D$f != k; V <- D$X[!a, , drop = FALSE]
    m <- tryCatch(suppressWarnings(fit(D$X[a, , drop = FALSE], D$y[a], grid[[i]])), error = function(e) NULL)
    S[i, ] <- S[i, ] + sapply(1:nb, function(b) if (is.null(m) || m[[b]]$size > RULES[b]) -Inf else tryCatch({ v <- sc(D$y[!a], suppressWarnings(m[[b]]$pred(V))); if (is.finite(v)) v else -Inf }, error = function(e) -Inf)) }
  full <- vector("list", length(grid)); P <- matrix(mean(D$y), nrow(D$Z), nb)
  for (b in 1:nb) for (i in order(-S[, b])) { if (is.null(full[[i]])) full[[i]] <- suppressWarnings(fit(D$X, D$y, grid[[i]])); m <- full[[i]][[b]]
    if (m$size <= RULES[b]) { p <- suppressWarnings(m$pred(D$Z)); P[, b] <- ifelse(is.finite(p), p, mean(D$y)); break } }
  P }

g50 <- list(); for (fz in c(TRUE, FALSE)) for (cf in c(.25, .05, .01)) for (mc in c(80, 40, 20, 10, 5)) g50[[length(g50) + 1]] <- list(fz = fz, cf = cf, mc = mc)
gct <- list(); for (al in c(.01, .05, .2)) for (mb in c(5, 15)) gct[[length(gct) + 1]] <- list(al = al, mb = mb)
for (f in files) { D <- rd(file.path(IN, f)); id <- sub("\\.bin$", "", f)
  gm <- list(); for (dg in 1:2) for (pen in c(2, 3)) gm[[length(gm) + 1]] <- list(dg = dg, pen = pen, cls = D$cls)
  M <- list(`Conditional inference tree` = list(fit_ctree, gct), MARS = list(fit_mars, gm)); if (D$cls) M[["C5.0"]] <- list(fit_c50, g50)
  for (k in names(M)) { o <- file.path(OUT, paste0(k, "__", id, ".bin")); if (file.exists(o)) next; t0 <- proc.time()[3]
    P <- tryCatch(tune(M[[k]][[1]], M[[k]][[2]], D), error = function(e) { cat("no result", k, id, "\n"); matrix(NA_real_, nrow(D$Z), length(RULES)) })
    z <- file(paste0(o, ".tmp"), "wb"); writeBin(as.double(proc.time()[3] - t0), z); writeBin(as.double(P), z); close(z); file.rename(paste0(o, ".tmp"), o) }
  cat(id, "\n") }
