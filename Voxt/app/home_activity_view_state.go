package main

import (
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// homeActivityWeeks is how many weeks the calendar shows: about five
// months, so the days keep a readable size beside the numbers.
const homeActivityWeeks = 22

// homeActivityStatViewState is one of the numbers beside the calendar:
// "12,345" and "characters".
type homeActivityStatViewState struct {
	Value string `json:"value"`
	Label string `json:"label"`
}

type homeActivityDayViewState struct {
	// Level is the square's shade (activity.Level); Future a day after
	// today, drawn empty.
	Level int `json:"level"`
	// Date, Count and Characters are the square's tooltip: its day, its
	// results or that it had none, and the characters those results wrote.
	Date       string `json:"date"`
	Count      string `json:"count"`
	Characters string `json:"characters,omitempty"`
	Future     bool   `json:"future,omitempty"`
}

type homeActivityViewState struct {
	// Any: the log has a result.
	Any    bool   `json:"any"`
	Period string `json:"period,omitempty"`
	// All three numbers cover the selected period. The calendar stays fixed.
	Stats []homeActivityStatViewState   `json:"stats"`
	Weeks [][7]homeActivityDayViewState `json:"weeks"`
}

// buildHomeActivityViewState lays out the weeks up to today.
func buildHomeActivityViewState(translator *i18n.Translator, log activity.Log, now time.Time, period string) homeActivityViewState {
	days := 30
	switch period {
	case "7d":
		days = 7
	case "90d":
		days = 90
	case "all":
		days = 0
	default:
		period = ""
	}
	state := homeActivityViewState{Any: len(log.Days) > 0, Period: period, Stats: homePeriodStats(translator, log, now, days)}
	today := activity.DayKey(now)
	weeks := activity.Weeks(now, homeActivityWeeks)
	state.Weeks = make([][7]homeActivityDayViewState, len(weeks))
	for week, days := range weeks {
		for weekday, day := range days {
			key := activity.DayKey(day)
			result := log.Get(day)
			viewDay := homeActivityDayViewState{
				Level: activity.Level(result.Count), Future: key > today,
				Date: homeActivityDate(translator, day), Count: homeActivityCount(translator, result.Count),
			}
			if result.Chars > 0 {
				viewDay.Characters = groupDigits(result.Chars) + " " + translator.N(result.Chars, "character", "characters")
			}
			state.Weeks[week][weekday] = viewDay
		}
	}
	return state
}

// homeActivityDate is a square's day, as its tooltip's first line says it.
func homeActivityDate(translator *i18n.Translator, day time.Time) string {
	if translator.Locale() == "zh-Hans" {
		return fmt.Sprintf("%d年%d月%d日", day.Year(), day.Month(), day.Day())
	}
	return day.Format("Jan 2, 2006")
}

// homeActivityCount is a square's results, its tooltip's second line.
func homeActivityCount(translator *i18n.Translator, count int) string {
	if count == 0 {
		return translator.T("No activity")
	}
	return translator.N(count, "%d result", "%d results", count)
}

func (day homeActivityDayViewState) summary() string {
	if day.Characters != "" {
		return day.Count + " " + day.Characters
	}
	return day.Count
}

func homeActivityMonth(translator *i18n.Translator, month time.Month) string {
	if translator.Locale() == "zh-Hans" {
		return fmt.Sprintf("%d月", month)
	}
	return month.String()[:3]
}

// Count local calendar days, including today, even across daylight saving changes.
func homePeriodStats(translator *i18n.Translator, log activity.Log, now time.Time, days int) []homeActivityStatViewState {
	first := ""
	if days > 0 {
		first = activity.DayKey(now.AddDate(0, 0, 1-days))
	}
	today := activity.DayKey(now)
	spoken := 0
	window := activity.Log{Days: make(map[string]activity.Day)}
	for key, day := range log.Days {
		if key >= first && key <= today {
			window.Days[key] = day
			spoken += day.Spoken
		}
	}
	saved, speed := "—", "—"
	typing, audio := insightsTyping(window)
	if audio > 0 && typing-audio >= time.Minute {
		saved = meetingLengthText(translator, typing-audio)
	}
	if rate := window.Stats(now).PerMinute; rate > 0 {
		speed = groupDigits(rate)
	}
	return []homeActivityStatViewState{
		{Value: groupDigits(spoken), Label: translator.N(spoken, "character spoken", "characters spoken")},
		{Value: saved, Label: translator.T("saved compared with typing")},
		{Value: speed, Label: translator.T("characters a minute")},
	}
}
