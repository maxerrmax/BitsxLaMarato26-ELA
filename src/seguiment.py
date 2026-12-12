"""Seguiment experimental amb veu i escenaris de deglució separats."""

from .inference import predict, predict_voice


def seguiment(cas, dia, rutes, *, visita=None):
    """Combina l'historial anterior i els vuit WAV del dia indicat.

    La visita opcional conté només observacions del mateix dia, sense el camp day.
    Cada escenari manté aquestes observacions fixes i varia exclusivament Q3.
    """
    anterior = predict(cas)
    if type(dia) is not int or dia <= anterior['day']:
        raise ValueError('El dia de seguiment ha de ser posterior a la darrera visita.')
    resultat = dict(research_only=True, day=dia, previous=anterior, confirmed=None,
                    scenarios={}, warning='La veu no assigna cap Q3 ni actualitza el risc clínic. '
                    'Els escenaris són hipotètics i no tenen probabilitats assignades.')
    if visita is not None:
        if not isinstance(visita, dict) or 'day' in visita:
            raise ValueError('Indiqueu el dia només a l’argument dia.')

        def avalua(q3):
            nova = dict(visita, day=dia, q3=q3)
            return predict(dict(cas, visits=[*cas['visits'], nova]))

        if visita.get('q3') is not None:
            resultat['confirmed'] = avalua(visita['q3'])
        else:
            resultat['scenarios'] = {str(q): avalua(q) for q in range(5)}
    resultat['voice'] = predict_voice(rutes, robust=True)
    return resultat
