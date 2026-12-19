import 'package:flutter/material.dart';
import 'app_theme.dart';

class MotionCheck extends StatelessWidget {
  const MotionCheck(
      {super.key,
      required this.value,
      required this.onChanged,
      required this.title,
      this.subtitle,
      this.secondary,
      this.activeColor,
      this.dense = false});
  final bool value, dense;
  final ValueChanged<bool?>? onChanged;
  final Widget title;
  final Widget? subtitle, secondary;
  final Color? activeColor;
  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final accent = activeColor ?? scheme.primary;
    return Padding(
        padding: const EdgeInsets.symmetric(vertical: 4),
        child: Material(
            color: value
                ? accent.withValues(alpha: .11)
                : AppTheme.color(context, AppTheme.surface),
            shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(13),
                side: BorderSide(
                    color:
                        value ? accent : scheme.outline.withValues(alpha: .68),
                    width: value ? 1.7 : 1)),
            clipBehavior: Clip.antiAlias,
            child: CheckboxListTile(
                value: value,
                onChanged: onChanged,
                title: title,
                subtitle: subtitle,
                dense: dense,
                secondary: secondary,
                activeColor: activeColor,
                contentPadding: const EdgeInsets.only(left: 12, right: 6))));
  }
}
