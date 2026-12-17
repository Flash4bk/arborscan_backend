/// Render only numeric fields from the frozen hourly record. Moisture is
/// stored in m³/m³ and displayed as a percentage of the soil volume.
List<String> archiveSoilRows(Map<String, dynamic> weather) {
  final layers = weather['soil_layers'];
  if (weather['source'] != 'Open-Meteo' || layers is! List) return [];
  final grid = weather['grid_point'];
  String measure(dynamic value, bool moisture) {
    if (value is! num || !value.isFinite) return 'нет данных';
    if (moisture && (value < 0 || value > 1)) return 'нет данных';
    final number = (moisture ? value * 100 : value)
        .toStringAsFixed(1)
        .replaceAll('.', ',');
    return moisture ? '$number %' : '$number °C';
  }

  return [
    if (grid is Map && grid['lat'] is num && grid['lon'] is num)
      'Центр ячейки Open-Meteo (${grid['lat']}, ${grid['lon']})',
    'Почва на начало часа съёмки по UTC. Влажность указана в процентах объёма.',
    for (final layer in layers.take(4))
      if (layer is Map &&
          layer['depth_cm'] is List &&
          layer['depth_cm'].length == 2 &&
          layer['depth_cm'][0] is int &&
          layer['depth_cm'][1] is int)
        "${layer['depth_cm'].join('–')} см · влажность ${measure(layer['moisture_m3_m3'], true)} · температура ${measure(layer['temperature_c'], false)}",
  ];
}
