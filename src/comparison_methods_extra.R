# MARS with the number of values in each model, and the methods in R tuned by the log loss. Uses the functions of comparison_methods.R.
# usage: Rscript comparison_methods_extra.R <split folder> <prediction folder> <worker> <workers> <limits, e.g. 8 or 4,8,16> <metric|loss> <methods, comma separated>
A <- commandArgs(TRUE)
HERE <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))
E <- tempfile(); dir.create(E); commandArgs <- function(...) c(E, E, "0", "1")   # an empty folder: only the functions are defined
source(file.path(HERE, "comparison_methods.R")); rm(commandArgs)
IN <- A[1]; OUT <- A[2]; w <- as.integer(A[3]); nw <- as.integer(A[4]); RULES <- as.integer(strsplit(A[5], ",")[[1]]); KEEP <- strsplit(A[7], ",")[[1]]
if (A[6] == "loss") auc <- function(y, p) { p <- pmin(pmax(p, 1e-4), 1 - 1e-4); mean(y * log(p) + (1 - y) * log(1 - p)) }

LOG <- NULL   # number of values in the model behind each call of pred; the last length(RULES) calls belong to the selected models
fit_mars <- function(X, y, s) lapply(RULES, function(B) { m <- if (s$cls) earth(X, y, degree = s$dg, nprune = B + 1, nk = 41, penalty = s$pen, glm = list(family = binomial)) else earth(X, y, degree = s$dg, nprune = B + 1, nk = 41, penalty = s$pen)
  k <- m$selected.terms; v <- c(length(k) - 1, sum(abs(m$dirs[k, , drop = FALSE]) == 1), length(k))   # terms, knots, coefficients with the constant
  list(size = 0, pred = function(Z) { LOG[[length(LOG) + 1]] <<- v; as.numeric(predict(m, Z, type = "response")) }) })

files <- sort(list.files(IN, pattern = "\\.bin$")); files <- files[(seq_along(files) - 1) %% nw == w]
for (f in files) { id <- sub("\\.bin$", "", f); if (all(file.exists(file.path(OUT, paste0(KEEP, "__", id, ".bin"))))) next
  D <- rd(file.path(IN, f)); gm <- list(); for (dg in 1:2) for (pen in c(2, 3)) gm[[length(gm) + 1]] <- list(dg = dg, pen = pen, cls = D$cls)
  M <- list(`Conditional inference tree` = list(fit_ctree, gct), MARS = list(fit_mars, gm)); if (D$cls) M[["C5.0"]] <- list(fit_c50, g50)
  for (k in intersect(names(M), KEEP)) { o <- file.path(OUT, paste0(k, "__", id, ".bin")); if (file.exists(o)) next; LOG <- list()
    P <- tryCatch(tune(M[[k]][[1]], M[[k]][[2]], D), error = function(e) { cat("no result", k, id, "\n"); matrix(NA_real_, nrow(D$Z), length(RULES)) })
    v <- if (k == "MARS" && length(LOG) >= length(RULES)) unlist(tail(LOG, length(RULES))) else rep(NA_real_, 3 * length(RULES))
    z <- file(paste0(o, ".tmp"), "wb"); writeBin(as.double(v), z); writeBin(as.double(P), z); close(z); file.rename(paste0(o, ".tmp"), o) }
  cat(id, "\n") }
