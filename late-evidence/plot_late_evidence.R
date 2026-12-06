args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
    stop("Usage: Rscript --vanilla plot_late_evidence.R RESULTS_DIRECTORY OUTPUT_PREFIX")
}
input <- args[[1]]
prefix <- args[[2]]
population <- read.csv(file.path(input, "population_results.csv"), stringsAsFactors = FALSE)
inference <- read.csv(file.path(input, "inference_checks.csv"), stringsAsFactors = FALSE)
population <- subset(population, scenario == "primary")

rules <- c("clarity_rating", "shared_early", "early_and_late")
labels <- c("Clarity rating", "Shared early evidence", "Early and late evidence")
colours <- c("#525252", "#D55E00", "#0072B2")
symbols <- c(15, 17, 16)
trials <- c(200, 400, 800, 1600)
positions <- seq_along(trials)

draw_panel_label <- function(label) {
    mtext(label, side = 3, line = 0.55, adj = 0, font = 2, cex = 0.97)
}

population_panel <- function() {
    control <- subset(population, condition == "control")
    informative <- subset(population, condition == "informative")
    control <- control[match(rules, control$rule), ]
    informative <- informative[match(rules, informative$rule), ]
    y_control <- control$conditional_confidence_information_bits
    y_informative <- informative$conditional_confidence_information_bits
    x <- seq_along(rules)
    plot(x, y_control, type = "n", xlim = c(0.6, 3.4), ylim = c(-0.005, 0.158),
         axes = FALSE, xlab = "", ylab = "", yaxs = "i", xaxs = "i")
    abline(h = seq(0, 0.15, 0.05), col = "#E5E5E5", lwd = 0.7)
    axis(2, at = seq(0, 0.15, 0.05), las = 1, cex.axis = 0.85, tck = -0.02)
    axis(1, at = x, labels = c("Clarity\nrating", "Shared early\nevidence", "Early and late\nevidence"),
         tick = FALSE, line = -0.18, cex.axis = 0.81)
    segments(x - 0.12, y_control, x + 0.12, y_informative, col = colours, lwd = 1.3)
    points(x - 0.12, y_control, col = colours, pch = 21, bg = "white", lwd = 1.2, cex = 1.06)
    points(x + 0.12, y_informative, col = colours, pch = 19, cex = 1.16)
    mtext("Conditional confidence information (bits)", side = 2, line = 2.55, cex = 0.87)
    legend("topleft", legend = c("Control sample", "Informative sample"), pch = c(21, 19),
           pt.bg = "white", bty = "n", cex = 0.81, inset = c(0.012, 0.015))
    draw_panel_label("A   Population information")
}

rejection_panel <- function(test_name, title, show_legend) {
    data <- subset(inference, test == test_name)
    plot(positions, positions, type = "n", xlim = c(0.8, 4.2), ylim = c(0, 1.03),
         axes = FALSE, xlab = "", ylab = "", yaxs = "i", xaxs = "i")
    abline(h = seq(0, 1, 0.25), col = "#E5E5E5", lwd = 0.7)
    abline(h = 0.05, col = "#969696", lwd = 0.8, lty = 2)
    axis(2, at = seq(0, 1, 0.25), labels = c("0", "25", "50", "75", "100"),
         las = 1, cex.axis = 0.85, tck = -0.02)
    axis(1, at = positions, labels = format(trials, big.mark = ",", trim = TRUE), cex.axis = 0.85, tck = -0.018)
    for (i in seq_along(rules)) {
        group <- data[data$rule == rules[[i]], ]
        group <- group[match(trials, group$trials_per_condition), ]
        x <- positions + 0.09 * (i - 2)
        segments(x, group$mc_95_low, x, group$mc_95_high, col = colours[[i]], lwd = 0.95)
        lines(x, group$reject_rate, col = colours[[i]], lwd = 1.2)
        points(x, group$reject_rate, col = colours[[i]], pch = symbols[[i]], cex = 0.96)
    }
    mtext("Rejection rate (%)", side = 2, line = 2.4, cex = 0.87)
    mtext("Trials per condition", side = 1, line = 2.5, cex = 0.87)
    if (show_legend) {
        legend("right", legend = labels, col = colours, pch = symbols,
               bty = "n", pt.cex = 0.85, cex = 0.77, inset = c(0.008, 0))
    }
    draw_panel_label(title)
}

draw <- function() {
    par(mfrow = c(1, 3), mar = c(3.9, 3.9, 1.65, 0.9), oma = c(1.8, 0.3, 2.85, 0.2),
        mgp = c(1.9, 0.46, 0), tcl = -0.25, family = "sans", bty = "n")
    population_panel()
    rejection_panel("late_assignment", "B   Late-evidence contrast", TRUE)
    rejection_panel("control_independence", "C   Residual information in control", FALSE)
    mtext("Confidence rules and the late-evidence experiment", outer = TRUE,
          side = 3, line = 0.65, adj = 0.03, font = 2, cex = 1.25)
    mtext("Primary scenario   |   Four clarity levels   |   Late strength 0.90   |   Error bars show 95% Monte Carlo intervals",
          outer = TRUE, side = 1, line = 0.44, adj = 0.03, cex = 0.75)
}

pdf(paste0(prefix, ".pdf"), width = 11.6, height = 4.60, bg = "white", useDingbats = FALSE)
draw()
invisible(dev.off())
