"""Shared Shiny shell for a sequence of slider experiments with a final simulation or a fixed history.

Each view has one control and one question. The lesson supplies the mathematics,
chart, ledger, notes, captions and downloads. Linked views share one slider, so changing views preserves the selected value.
"""

from shiny import reactive, render, ui

from _ui import icon, lesson_header, unit_name


def visual(modes):
    return ui.tags.section(
        ui.div(
            ui.h2(ui.output_text("chart_title", inline=True)),
            ui.input_radio_buttons("mode", "View", modes, inline=True),
            class_="plot-heading",
        ),
        ui.output_ui("legend"),
        ui.output_ui("chart"),
        ui.div(ui.output_ui("caption"), class_="caption", aria_live="polite"),
        class_="panel figure-panel",
    )


def controls(settings, questions, linked=(), redraw=True):
    draw_condition = "input.mode === 'sim'" if "sim" in settings else "true"
    return ui.tags.aside(
        ui.div(
            ui.div(
                ui.h2(ui.output_text("control", inline=True)),
                ui.output_text("current", inline=True),
                class_="control-top",
            ),
            ui.div(
                ui.input_action_button(
                    "less", icon("minus"), aria_label="Decrease selected value"
                ),
                *(
                    ui.panel_conditional(
                        " || ".join(f"input.mode === '{mode}'" for mode in linked)
                        if key in linked
                        else f"input.mode === '{key}'",
                        ui.input_slider(
                            key,
                            title,
                            low,
                            high,
                            initial,
                            step=step,
                            sep=",",
                            width="100%",
                        ),
                    )
                    for key, (title, low, high, step, initial) in settings.items()
                    if key not in linked[1:]
                ),
                ui.input_action_button(
                    "more", icon("plus"), aria_label="Increase selected value"
                ),
                class_="adjust",
            ),
            ui.output_ui("meaning", aria_live="polite"),
            ui.panel_conditional(
                draw_condition if redraw else "false",
                ui.div(
                    ui.input_action_button("draw", "Draw again", icon=icon("reset")),
                    ui.output_text("sample", inline=True),
                    class_="resample",
                ),
            ),
            class_="setting",
        ),
        ui.div(
            ui.div(icon("target"), "Your turn", class_="kicker"),
            ui.input_radio_buttons(
                "answer", *questions[next(iter(settings))][:2], selected=[]
            ),
            ui.input_action_button(
                "check",
                ui.span("Check answer", icon("next")),
                class_="btn-primary",
                disabled=True,
            ),
            ui.output_ui("feedback", aria_live="polite"),
            ui.panel_conditional(
                "output.graded === 'yes'", ui.input_action_button("compare", "Continue")
            ),
            ui.div(ui.output_text("graded"), class_="sr-only", aria_hidden="true"),
            class_="practice",
        ),
        class_="panel controls",
    )


def lesson_page(
    code,
    title,
    prompt,
    stylesheet,
    modes,
    settings,
    questions,
    *,
    linked=(),
    redraw=True,
):
    return layout(
        code,
        title,
        prompt,
        stylesheet,
        visual(modes),
        controls(settings, questions, linked, redraw),
    )


def layout(code, title, prompt, stylesheet, figure, panel):
    return ui.page_fluid(
        lesson_header(code),
        ui.tags.style(stylesheet.read_text(encoding="utf-8")),
        ui.tags.main(
            ui.div(
                ui.div(
                    ui.div(ui.span(code), unit_name(code), class_="eyebrow"),
                    ui.h1(title),
                    ui.p(prompt),
                ),
                ui.input_action_button("reset", "Reset lesson", icon=icon("reset")),
                class_="intro",
            ),
            ui.div(figure, panel, class_="workspace"),
            ui.tags.section(
                ui.div(
                    ui.h2(icon("ledger"), ui.output_text("table_title", inline=True)),
                    ui.download_button(
                        "ledger_csv", "Download CSV", icon=icon("download")
                    ),
                    class_="ledger-title",
                ),
                ui.output_ui("ledger"),
                class_="panel ledger",
            ),
            class_="wrap",
        ),
        title=f"{code} · {title} | Ruin Theory",
        lang="en",
    )


def practice(
    input, settings, questions, hints, initial_seed, *, linked=(), advance_seed=None
):
    """Bind question, stepping, reset and redraw handlers to this Shiny session."""
    order = list(settings)
    seed = reactive.value(initial_seed)
    submitted = reactive.value(None)

    def slider():
        return linked[0] if input.mode() in linked else input.mode()

    @reactive.calc
    def selected():
        return input[slider()]()

    @reactive.effect
    @reactive.event(input.draw)
    def draw_again():
        seed.set(seed.get() + 1 if advance_seed is None else advance_seed(seed.get()))

    @reactive.effect
    @reactive.event(input.less)
    def decrease():
        _, low, _, step, _ = settings[input.mode()]
        ui.update_slider(slider(), value=max(low, round(selected() - step, 6)))

    @reactive.effect
    @reactive.event(input.more)
    def increase():
        _, _, high, step, _ = settings[input.mode()]
        ui.update_slider(slider(), value=min(high, round(selected() + step, 6)))

    @reactive.effect
    @reactive.event(input.reset)
    def reset():
        seed.set(initial_seed)
        for key, setting in settings.items():
            if key not in linked[1:]:
                ui.update_slider(key, value=setting[-1])
        ui.update_radio_buttons("mode", selected=order[0])

    @reactive.effect
    @reactive.event(input.mode, input.reset)
    def question():
        submitted.set(None)
        prompt, choices, _, _, label = questions[input.mode()]
        ui.update_radio_buttons("answer", label=prompt, choices=choices, selected=[])
        ui.update_action_button("compare", label=label)

    @reactive.effect
    def buttons():
        _, low, high, _, _ = settings[input.mode()]
        ui.update_action_button("less", disabled=selected() == low)
        ui.update_action_button("more", disabled=selected() == high)
        ui.update_action_button(
            "check", disabled=not input.answer() or bool(submitted.get())
        )

    @reactive.effect
    @reactive.event(input.check)
    def grade():
        if input.answer() in questions[input.mode()][1]:
            submitted.set(input.answer())

    @reactive.effect
    @reactive.event(input.compare)
    def compare():
        destination = order[(order.index(input.mode()) + 1) % len(order)]
        if destination not in linked:
            ui.update_slider(destination, value=settings[destination][-1])
        ui.update_radio_buttons("mode", selected=destination)

    @render.text
    def graded():
        return "yes" if submitted.get() else "no"

    @render.text
    def control():
        return settings[input.mode()][0]

    @render.text
    def sample():
        return f"Seed {seed.get()}"

    @render.ui
    def feedback():
        answer = submitted.get()
        if answer not in questions[input.mode()][1]:
            return ui.p(hints[input.mode()], class_="hint")
        _, choices, key, reason, _ = questions[input.mode()]
        good = answer == key
        return ui.TagList(
            ui.p("You chose ", ui.strong(choices[answer]), ".", class_="picked"),
            ui.div(
                ui.strong("Correct. " if good else f"Answer — {choices[key]}. "),
                reason,
                class_="result " + ("success" if good else "retry"),
            ),
        )

    return seed, selected
